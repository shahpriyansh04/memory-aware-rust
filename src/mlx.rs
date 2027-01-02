//! Optional MLX-LM binding. Rust owns request identity, limits, and progression.
//! A dedicated Python child owns all MLX arrays and isolates process-wide Metal state.
use crate::engine::{Advance, Backend};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, ChildStdout, Command, Stdio},
};

#[derive(Deserialize)]
struct Reply {
    value: Value,
}
type Step = (Vec<(u64, u64)>, Vec<(u64, u32, Option<String>)>);
#[derive(Default)]
struct Row {
    id: u64,
    consumed: u64,
    finished: bool,
}

#[derive(Deserialize)]
struct QwenConfig {
    model_type: String,
    max_position_embeddings: u64,
    vocab_size: u64,
    hidden_size: u64,
    num_hidden_layers: u64,
    num_attention_heads: u64,
    num_key_value_heads: u64,
    head_dim: Option<u64>,
}
impl QwenConfig {
    fn bytes_per_token(&self, scalar_bytes: u64) -> Result<u64, String> {
        if self.model_type != "qwen2"
            || self.max_position_embeddings == 0
            || self.vocab_size == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            || !self.hidden_size.is_multiple_of(self.num_attention_heads)
        {
            return Err("unsupported Qwen2 configuration".into());
        }
        let width = self.hidden_size / self.num_attention_heads;
        if self.head_dim.is_some_and(|dim| dim != width) {
            return Err("inconsistent head dimensions".into());
        }
        [
            2,
            self.num_hidden_layers,
            self.num_key_value_heads,
            width,
            scalar_bytes,
        ]
        .into_iter()
        .try_fold(1u64, u64::checked_mul)
        .filter(|&n| n > 0)
        .ok_or_else(|| "invalid KV geometry".to_owned())
    }
}

pub struct MlxBackend {
    child: Child,
    output: BufReader<ChildStdout>,
    groups: BTreeMap<u64, BTreeMap<u64, Row>>,
    context: u64,
    vocabulary: u64,
    bytes_per_token: u64,
    block_tokens: u64,
    stats: [u64; 4],
    peak: u64,
    control: bool,
    /// The process or the device failed, so nothing more can run.
    lost: bool,
}
impl MlxBackend {
    pub fn load(path: &Path, budget: u64) -> Result<Self, String> {
        Self::start(path, budget, false)
    }
    /// Use the upstream BatchGenerator and its own chunk size, no custom caches or EOS.
    pub fn control(path: &Path, budget: u64) -> Result<Self, String> {
        Self::start(path, budget, true)
    }
    fn start(path: &Path, budget: u64, control: bool) -> Result<Self, String> {
        let path = path.canonicalize().map_err(|e| e.to_string())?;
        let file = std::fs::File::open(path.join("config.json")).map_err(|e| e.to_string())?;
        let cfg: QwenConfig = serde_json::from_reader(file).map_err(|e| e.to_string())?;
        cfg.bytes_per_token(1)?;
        let mut weights = 0u64;
        for file in path.read_dir().map_err(|e| e.to_string())? {
            let file = file.map_err(|e| e.to_string())?;
            if file.path().extension().is_some_and(|x| x == "safetensors") {
                weights = weights.saturating_add(file.metadata().map_err(|e| e.to_string())?.len());
            }
        }
        if weights == 0 || weights > budget {
            return Err("missing or oversized safetensors".into());
        }
        let mut child =
            Command::new(std::env::var_os("MLX_PYTHON").unwrap_or_else(|| "python3".into()))
                .args(["-I", "-u", "-c", BINDING])
                .env("HF_HUB_OFFLINE", "1")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .map_err(|e| e.to_string())?;
        let output = BufReader::new(child.stdout.take().unwrap());
        let mut model = Self {
            child,
            output,
            groups: BTreeMap::new(),
            context: cfg.max_position_embeddings,
            vocabulary: cfg.vocab_size,
            bytes_per_token: 0,
            block_tokens: 0,
            stats: [0; 4],
            peak: 0,
            control,
            lost: false,
        };
        // Quantized weights do not determine the actual KV scalar type. Probe one block.
        let (scalar, block, allocated): (u64, u64, u64) =
            model.call(json!(["load", path, control]))?;
        model.bytes_per_token = cfg.bytes_per_token(scalar)?;
        if block == 0 || model.bytes_per_token.checked_mul(block) != Some(allocated) {
            return Err("measured KV allocation disagrees with model geometry".into());
        }
        model.block_tokens = block;
        if model.stats[0] > budget {
            return Err("loaded model exceeds budget".into());
        }
        Ok(model)
    }
    fn call<T: DeserializeOwned>(&mut self, request: Value) -> Result<T, String> {
        let sent = writeln!(self.child.stdin.as_mut().unwrap(), "{request}");
        let mut line = String::new();
        if sent.is_err() || self.output.read_line(&mut line).is_err() || line.is_empty() {
            self.lost = true;
            return Err("MLX device process exited".into());
        }
        let result: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        if let Some(memory) = result.get("memory") {
            self.stats = serde_json::from_value(memory.clone()).map_err(|e| e.to_string())?;
            self.peak = self.peak.max(self.stats[3]);
        }
        if let Some(reason) = result["error"].as_str() {
            // Any other failure of the library means that the device cannot be trusted.
            self.lost |=
                reason.starts_with("RuntimeError") && !crate::engine::out_of_memory(reason);
            return Err(reason.to_owned());
        }
        let reply: Reply = serde_json::from_value(result).map_err(|e| e.to_string())?;
        serde_json::from_value(reply.value).map_err(|e| e.to_string())
    }
    pub fn render(&mut self, messages: &[(String, String)]) -> Result<Vec<u32>, String> {
        self.call(json!(["render", messages]))
    }
    pub fn decode(&mut self, tokens: &[u32]) -> Result<String, String> {
        self.call(json!(["decode", tokens]))
    }
    pub fn end_tokens(&mut self) -> Result<Vec<u32>, String> {
        self.call(json!(["ends"]))
    }
    pub fn release_unused(&mut self) -> Result<(), String> {
        self.call(json!(["clear"]))
    }
    /// Active, live KV, allocator cache and peak bytes since previous operation.
    pub fn measurements(&self) -> [u64; 4] {
        self.stats
    }
    pub fn process(&self) -> u32 {
        self.child.id()
    }
    pub fn peak(&self) -> u64 {
        self.peak
    }
    pub fn reset_peak(&mut self) {
        self.peak = self.stats[0];
    }
    pub fn bytes_per_token(&self) -> u64 {
        self.bytes_per_token
    }
    pub fn block_tokens(&self) -> u64 {
        self.block_tokens
    }
    pub fn context(&self) -> u64 {
        self.context
    }
    pub fn insert_sampled(
        &mut self,
        g: u64,
        id: u64,
        prompt: &[u32],
        limit: u64,
        sampling: (f32, f32),
        stop: bool,
    ) -> Result<(), String> {
        self.insert_until(g, id, prompt, limit, sampling, json!(stop))
    }
    /// `stop` is a list of end tokens, `true` for those of the model or `false` for none.
    pub fn insert_until(
        &mut self,
        g: u64,
        id: u64,
        prompt: &[u32],
        limit: u64,
        sampling: (f32, f32),
        stop: Value,
    ) -> Result<(), String> {
        if limit == 0
            || prompt.is_empty()
            || prompt.len() as u64 > self.context.saturating_sub(limit)
            || prompt.iter().any(|&t| t as u64 >= self.vocabulary)
        {
            return Err("invalid prompt or reply limit".into());
        }
        let (temp, p) = sampling;
        if !temp.is_finite() || temp < 0. || !(0.0..=1.0).contains(&p) {
            return Err("invalid sampling settings".into());
        }
        if self.groups.values().flatten().any(|(_, r)| r.id == id)
            || self.groups.get(&g).map_or(
                self.groups.len() >= if self.control { 1 } else { 8 },
                |rows| !self.control && rows.len() >= 32,
            )
        {
            return Err("duplicate id or capacity exceeded".into());
        }
        let uid = self.call(json!(["insert", g, prompt, limit, temp, p, stop]))?;
        self.groups.entry(g).or_default().insert(
            uid,
            Row {
                id,
                ..Default::default()
            },
        );
        Ok(())
    }
    fn close_empty(&mut self, g: u64) -> Result<(), String> {
        if self.groups[&g].is_empty() {
            self.groups.remove(&g);
            self.call::<()>(json!(["destroy", g]))?;
        }
        Ok(())
    }
}
impl Backend for MlxBackend {
    fn memory(&self) -> (u64, u64) {
        (self.stats[0], self.stats[1])
    }
    fn reusable(&self) -> u64 {
        self.stats[2]
    }
    fn peak_seen(&self) -> u64 {
        self.stats[3]
    }
    fn release_unused(&mut self) -> Result<(), String> {
        MlxBackend::release_unused(self)
    }
    fn is_alive(&self) -> bool {
        !self.lost
    }
    fn destroy(&mut self, g: u64, _: &[u64]) -> Result<(), String> {
        self.groups.remove(&g);
        self.call(json!(["destroy", g]))
    }
    fn insert(&mut self, g: u64, id: u64, prompt: &[u32], reply: u64) -> Result<(), String> {
        self.insert_sampled(g, id, prompt, reply, (0., 1.), false)
    }
    fn step(&mut self, g: u64, chunk: u64) -> Result<Vec<Advance>, String> {
        if chunk == 0 || !self.groups.contains_key(&g) {
            return Err("invalid chunk or group".into());
        }
        let (prefill, decode): Step = self.call(json!(["step", g, chunk]))?;
        let rows = self.groups.get_mut(&g).unwrap();
        let mut events = Vec::new();
        for (uid, n) in prefill {
            let row = rows.get_mut(&uid).ok_or("unexpected prompt")?;
            let consumed = n.checked_sub(row.consumed).ok_or("negative progress")?;
            row.consumed = n;
            events.push(Advance {
                id: row.id,
                consumed,
                tokens: vec![],
                finish: None,
            });
        }
        for (uid, t, finish) in decode {
            let id = rows.get(&uid).ok_or("unexpected reply")?.id;
            if finish.is_some() {
                rows.get_mut(&uid).unwrap().finished = true;
            }
            events.push(Advance {
                id,
                consumed: 0,
                tokens: vec![t],
                finish,
            });
        }
        self.close_empty(g)?;
        Ok(events)
    }
    fn remove(&mut self, g: u64, id: u64) -> Result<(), String> {
        let uid = self
            .groups
            .get(&g)
            .ok_or("unknown group")?
            .iter()
            .find(|(_, r)| r.id == id)
            .ok_or("unknown row")?
            .0
            .to_owned();
        if !self.groups[&g][&uid].finished {
            self.call::<()>(json!(["remove", g, uid]))?;
        }
        self.groups.get_mut(&g).unwrap().remove(&uid);
        self.close_empty(g)
    }
}
impl Drop for MlxBackend {
    fn drop(&mut self) {
        drop(self.child.stdin.take());
        let _ = self.child.wait();
    }
}

const BINDING: &str = r#"
"""Local-only MLX-LM binding. One subprocess owns the model and all streams."""
import contextlib
import json
from pathlib import Path
import sys

import mlx.core as mx
from mlx_lm import utils
from mlx_lm.generate import BatchGenerator, StopSequences
from mlx_lm.models.cache import BatchKVCache, KVCache
from mlx_lm.sample_utils import make_sampler


class Dense(BatchKVCache):
    """Round allocated columns after growth, compaction and merging."""
    def resize(self, length, skip=0):
        if self.keys is None:
            return
        width = ((length + self.step - 1) // self.step) * self.step
        if not skip and width == self.keys.shape[2]:
            return

        def fit(x):
            data = x[:, :, skip:skip + width, :]
            if data.shape[2] == width:
                return mx.contiguous(data)
            return mx.pad(data, [(0, 0), (0, 0), (0, width - data.shape[2]), (0, 0)])

        self.keys, self.values = map(fit, (self.keys, self.values))
        mx.async_eval(self.keys, self.values)

    def update_and_fetch(self, keys, values):
        self.resize(self._idx + keys.shape[2])
        return super().update_and_fetch(keys, values)

    def compact(self):
        gap = min(self.left_padding.tolist(), default=0)
        if gap:
            self._idx -= gap
            self.left_padding -= gap
        self.resize(self._idx, gap)
        if self.keys is not None:
            # Start the copy now. Until it runs, the memory of removed rows stays in use.
            mx.async_eval(self.keys, self.values)

    def extend(self, other):
        super().extend(other)
        self.compact()

    def filter(self, batch_indices):
        super().filter(batch_indices)
        self.compact()

    def finalize(self):
        super().finalize()
        self.compact()


class Empty(KVCache):
    @classmethod
    def merge(cls, caches):
        return Dense([0 for _ in caches])


class Device:
    def __init__(self):
        self.groups = {}
        self.old_limit = None

    def load(self, path, control):
        root = Path(path).resolve(strict=True)
        self.model, self.tok = utils.load(root, tokenizer_config={"trust_remote_code": False})
        self.control = control
        self.base = self.tok.backend_tokenizer
        self.base.no_truncation()
        self.base.no_padding()
        if not self.tok.has_chat_template or not self.tok.eos_token_ids:
            raise ValueError("chat template and EOS required")
        self.old_limit = utils.maybe_set_recommended_wired_limit()
        probe = [BatchKVCache([0]) for _ in self.model.layers]
        mx.eval(self.model(mx.array([[0]]), cache=probe))
        mx.eval([c.state for c in probe])
        return [probe[0].keys.dtype.size, BatchKVCache.step, sum(c.nbytes for c in probe)]

    def insert(self, group, tokens, limit, temp, top_p, stop):
        if group not in self.groups:
            self.sync()
            gen = BatchGenerator(self.model, completion_batch_size=8 if self.control else 32,
                                 prefill_batch_size=8 if self.control else 32)
            if not hasattr(gen, "_old_wired_limit"):
                raise RuntimeError("incompatible MLX-LM version")
            gen._old_wired_limit = None
            self.groups[group] = gen
        opts = {}
        if not self.control:
            opts["caches"] = [[Empty() for _ in self.model.layers]]
            if stop:
                opts["stop_sequences"] = [StopSequences([(t,) for t in (self.tok.eos_token_ids if stop is True else stop)])]
            if temp >= 0.0001 and top_p > 0:
                sampler = make_sampler(temp=temp, top_p=top_p)
                opts["samplers"] = [lambda logits: sampler(logits.astype(mx.float32))]
        return self.groups[group].insert([tokens], [limit], **opts)[0]

    def step(self, group, chunk):
        gen = self.groups[group]
        if not self.control:
            gen.prefill_step_size = chunk
        prompts, replies = gen.next()
        return ([[p.uid, p.progress[0]] for p in prompts],
                [[r.uid, int(r.token), r.finish_reason] for r in replies])

    def remove(self, group, uid):
        gen = self.groups[group]
        mx.synchronize(gen.stream)
        with mx.stream(gen.stream):
            gen.remove([uid])

    def destroy(self, group):
        gen = self.groups.pop(group, None)
        if gen is not None:
            mx.synchronize(gen.stream)
            gen.close()

    def render(self, pairs):
        try:
            chat = [dict(role=r, content=c) for r, c in pairs]
            text = self.tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            return self.base.encode(text, add_special_tokens=False).ids
        except Exception:
            raise ValueError("template rejected input") from None

    def decode(self, tokens):
        return self.base.decode(tokens, skip_special_tokens=True)

    def sync(self):
        for gen in self.groups.values():
            mx.synchronize(gen.stream)

    def measure(self):
        self.sync()
        active = mx.get_active_memory()
        live = sum(g.prompt_cache_nbytes for g in self.groups.values())
        result = [active, live, mx.get_cache_memory(), max(active, mx.get_peak_memory())]
        mx.reset_peak_memory()
        return result

    def close(self):
        try:
            for group in list(self.groups):
                self.destroy(group)
        finally:
            if self.old_limit is not None:
                mx.set_wired_limit(self.old_limit)


def serve():
    device = Device()
    actions = {k: getattr(device, k) for k in
               ("load", "insert", "step", "remove", "destroy", "render", "decode")}
    actions["clear"] = mx.clear_cache
    actions["ends"] = lambda: sorted(device.tok.eos_token_ids)
    try:
        for line in sys.stdin:
            try:
                name, *args = json.loads(line)
                if name == "quit":
                    break
                result = actions[name](*args)
                response = dict(value=result, memory=device.measure())
            except Exception as exc:
                response = dict(error=f"{type(exc).__name__}: {exc}")
                exc = None
                try:
                    response["memory"] = device.measure()
                except Exception:
                    pass
            print(json.dumps(response), file=sys.__stdout__, flush=True)
    finally:
        device.close()


with contextlib.redirect_stdout(sys.stderr):
    serve()
"#;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geometry_uses_kv_heads_and_runtime_precision() {
        let mut cfg = QwenConfig {
            model_type: "qwen2".into(),
            vocab_size: 152064,
            max_position_embeddings: 32768,
            hidden_size: 3584,
            num_hidden_layers: 28,
            num_attention_heads: 28,
            num_key_value_heads: 4,
            head_dim: None,
        };
        assert_eq!(cfg.bytes_per_token(2).unwrap(), 56 * 1024);
        assert_eq!(cfg.bytes_per_token(4).unwrap(), 112 * 1024);
        cfg.num_hidden_layers = u64::MAX;
        assert!(cfg.bytes_per_token(2).is_err());
        cfg.num_attention_heads = 0;
        assert!(cfg.bytes_per_token(2).is_err());
    }
    #[test]
    #[ignore = "requires MLX_MODEL local checkpoint and MLX_PYTHON"]
    fn mlx_group_parity() -> Result<(), String> {
        let path = std::env::var("MLX_MODEL").unwrap();
        let mut model = MlxBackend::load(Path::new(&path), u64::MAX)?;
        let prompt = model.render(&[("user".into(), "🌐 hello".into())])?;
        assert!(model.decode(&prompt)?.contains("🌐 hello"));
        assert!(model.insert(0, 0, &[u32::MAX], 1).is_err());
        let mut run = |ids: &[u64]| -> Result<BTreeMap<u64, Vec<u32>>, String> {
            for &id in ids {
                model.insert(0, id, &prompt[id as usize..], 6)?;
            }
            let mut tokens = BTreeMap::<u64, Vec<u32>>::new();
            for i in 0..100 {
                for event in model.step(0, 7)? {
                    tokens.entry(event.id).or_default().extend(event.tokens);
                    if event.finish.is_some() {
                        model.remove(0, event.id)?;
                    }
                }
                if i == 0 {
                    assert_eq!(
                        model.memory().1,
                        model.block_tokens() * model.bytes_per_token() * ids.len() as u64
                    );
                }
                if i == 0 && ids.len() == 3 {
                    model.remove(0, 2)?;
                }
                if model.groups.is_empty() {
                    return Ok(tokens);
                }
            }
            Err("no completion".into())
        };
        let together = run(&[1, 2, 3])?;
        for id in [1, 3] {
            assert_eq!(together[&id].len(), 6);
            assert_eq!(together[&id], run(&[id])?[&id]);
        }
        assert_eq!(model.memory().1, 0);
        Ok(())
    }
}
