//! A single llama.cpp context with one native sequence for each active row.
//! Rust owns reservations, sequence reuse, chunking and end conditions.
use crate::{
    budgets,
    engine::{Advance, Backend},
    memory::MIB,
    mlx::MlxBackend,
    protocol::Model,
};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command, Stdio},
};

pub fn python() -> std::ffi::OsString {
    std::env::var_os("LLAMA_PYTHON").unwrap_or_else(|| "python3".into())
}
fn model_file(path: &Path) -> Result<PathBuf, String> {
    if path.is_file() {
        return Ok(path.into());
    }
    let mut files = vec![];
    for entry in path.read_dir().map_err(|e| e.to_string())? {
        let p = entry.map_err(|e| e.to_string())?.path();
        if p.extension().is_some_and(|s| s == "gguf") {
            let name = p.file_stem().unwrap().to_string_lossy();
            if !name.contains("-of-") || name.contains("-00001-of-") {
                files.push(p);
            }
        }
    }
    if files.len() != 1 {
        return Err("Expected a single GGUF model".into());
    }
    Ok(files.pop().unwrap())
}
fn capacity(budget: u64, fixed: u64, bpt: u64) -> Result<u64, String> {
    let free = budget
        .saturating_sub(budgets::safety_margin(budget))
        .saturating_sub(256 * MIB)
        .saturating_sub(fixed);
    let n = free.checked_div(bpt).unwrap_or(0).min(65536) / 256 * 256;
    if n < 1024 {
        return Err("Insufficient GGUF cache capacity".into());
    }
    Ok(n)
}
struct Row {
    seq: u32,
    prompt: Vec<u32>,
    pos: usize,
    last: Option<u32>,
    generated: u64,
    limit: u64,
    stop: Stop,
}
/// What ends a reply before its limit.
pub enum Stop {
    Never,
    Model,
    Tokens(Vec<u32>),
}
pub struct Llama {
    child: Child,
    output: BufReader<ChildStdout>,
    rows: BTreeMap<(u64, u64), Row>,
    context: u64,
    bpt: u64,
    cells: u64,
    active: u64,
    vocab: u64,
    lost: bool,
}
impl Drop for Llama {
    fn drop(&mut self) {
        drop(self.child.stdin.take());
        let _ = self.child.wait();
    }
}
impl Llama {
    fn call<T: DeserializeOwned>(&mut self, args: Value) -> Result<T, String> {
        let sent = writeln!(self.child.stdin.as_mut().unwrap(), "{args}");
        let mut line = String::new();
        if sent.is_err() || self.output.read_line(&mut line).is_err() || line.is_empty() {
            self.lost = true;
            return Err(
                "llama.cpp process stopped. Check LLAMA_PYTHON and llama-cpp-python 0.3.38.".into(),
            );
        }
        let v: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        if v["error"].is_string() {
            self.lost |= v["error"] == "ConnectionError";
            return Err(format!("llama.cpp failed in {} ({})", args[0], v["error"]));
        }
        serde_json::from_value(v).map_err(|e| e.to_string())
    }
    pub fn load(path: &Path, budget: u64) -> Result<Self, String> {
        let file = model_file(path)?;
        let fixed = budgets::weight_bytes(path)
            .map_err(|e| e.to_string())?
            .saturating_add(512 * MIB);
        if fixed >= budget {
            return Err("GGUF exceeds memory budget".into());
        }
        let mut child = Command::new(python())
            .args(["-I", "-u", "-c", BINDING])
            .stderr(Stdio::null())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        let output = BufReader::new(child.stdout.take().unwrap());
        let mut d = Self {
            child,
            output,
            rows: BTreeMap::new(),
            context: 0,
            bpt: 0,
            cells: 0,
            active: 0,
            lost: false,
            vocab: 0,
        };
        let (context, bpt, vocab): (u64, u64, u64) = d.call(json!(["open", file]))?;
        let mut cells = capacity(budget, fixed, bpt)?;
        loop {
            let (actual, kv, count, scratch): (u64, u64, u64, u64) =
                d.call(json!(["allocate", cells]))?;
            if actual != cells
                || context == 0
                || vocab == 0
                || count == 0
                || kv.abs_diff(cells * bpt) > count * MIB / 100
            {
                return Err("Invalid GGUF cache geometry".into());
            }
            let base = fixed.saturating_add(scratch);
            // The working buffers shrink with the cache, so a smaller one may still fit.
            let fitting = match capacity(budget, base, bpt) {
                Err(_) if cells > 1024 => (cells / 2 / 256 * 256).max(1024),
                found => found?,
            };
            if fitting >= cells {
                d.active = base + cells * bpt;
                break;
            }
            cells = fitting;
        }
        d.cells = cells;
        d.context = context.min(cells);
        d.bpt = bpt;

        d.vocab = vocab;
        Ok(d)
    }
    /// Cache bytes that hold tokens now. They are part of the cells made at load.
    fn live(&self) -> u64 {
        self.rows.values().map(|r| r.pos as u64 * self.bpt).sum()
    }
    fn add(
        &mut self,
        g: u64,
        id: u64,
        p: &[u32],
        n: u64,
        s: (f32, f32),
        stop: Stop,
    ) -> Result<(), String> {
        let total = p.len() as u64 + n.min(self.context);
        if n == 0
            || n > self.context
            || total > self.context
            || p.is_empty()
            || p.iter().any(|&t| t as u64 >= self.vocab)
            || self.rows.contains_key(&(g, id))
            || total
                + self
                    .rows
                    .values()
                    .map(|r| r.prompt.len() as u64 + r.limit)
                    .sum::<u64>()
                > self.cells
        {
            return Err("Invalid or oversized GGUF row".into());
        }
        let seq = (0..64)
            .find(|i| self.rows.values().all(|r| r.seq != *i))
            .ok_or("Sequence capacity exceeded")?;
        self.call::<()>(json!(["start", seq, s]))?;
        self.rows.insert(
            (g, id),
            Row {
                seq,
                prompt: p.to_vec(),
                pos: 0,
                last: None,
                generated: 0,
                limit: n,
                stop,
            },
        );
        Ok(())
    }
}
impl Backend for Llama {
    fn memory(&self) -> (u64, u64) {
        (self.active, 0)
    }
    fn is_alive(&self) -> bool {
        !self.lost
    }
    fn insert(&mut self, g: u64, id: u64, p: &[u32], n: u64) -> Result<(), String> {
        self.add(g, id, p, n, (0., 1.), Stop::Never)
    }
    fn remove(&mut self, g: u64, id: u64) -> Result<(), String> {
        let seq = self.rows.get(&(g, id)).ok_or("Unknown GGUF row")?.seq;
        self.call::<()>(json!(["remove", seq]))?;
        self.rows.remove(&(g, id));
        Ok(())
    }
    fn step(&mut self, g: u64, chunk: u64) -> Result<Vec<Advance>, String> {
        if chunk == 0 {
            return Err("Invalid chunk".into());
        }
        let mut feeds = Vec::new();
        for (&(_, id), r) in self.rows.range((g, 0)..=(g, u64::MAX)) {
            if r.generated >= r.limit {
                continue;
            }
            let (tokens, used) = if let Some(t) = r.last {
                (vec![t], 0)
            } else {
                let end = r.pos.saturating_add(chunk as usize).min(r.prompt.len());
                (r.prompt[r.pos..end].to_vec(), end - r.pos)
            };
            feeds.push((
                id,
                r.seq,
                r.pos,
                tokens,
                r.pos + used >= r.prompt.len(),
                used,
            ));
        }
        let picks: BTreeMap<u32, (u32, bool)> = self.call(json!(["step", feeds]))?;
        let mut out = vec![];
        for (id, seq, _, tokens, pick, used) in feeds {
            let r = self.rows.get_mut(&(g, id)).unwrap();
            r.pos += tokens.len();
            let mut a = Advance {
                id,
                consumed: used as u64,
                tokens: vec![],
                finish: None,
            };
            if pick {
                let &(t, eos) = picks.get(&seq).ok_or("Missing GGUF scores")?;
                r.last = Some(t);
                r.generated += 1;
                a.tokens.push(t);
                let stop = match &r.stop {
                    Stop::Never => false,
                    Stop::Model => eos,
                    Stop::Tokens(ends) => ends.contains(&t),
                };
                if stop {
                    a.finish = Some("stop".into())
                } else if r.generated == r.limit {
                    a.finish = Some("length".into())
                }
            }
            out.push(a)
        }
        Ok(out)
    }
}

pub enum Runtime {
    Mlx(MlxBackend),
    Llama(Llama),
}
impl Runtime {
    pub fn load(model: &Model, budget: u64) -> Result<Self, String> {
        match model.backend.as_str() {
            "mlx" => MlxBackend::load(model.path.as_ref(), budget).map(Self::Mlx),
            "llamacpp" => Llama::load(model.path.as_ref(), budget).map(Self::Llama),
            _ => Err("Unsupported backend".into()),
        }
    }
    pub fn context(&self) -> u64 {
        match self {
            Self::Mlx(d) => d.context(),
            Self::Llama(d) => d.context,
        }
    }
    pub fn cells(&self) -> Option<u64> {
        match self {
            Self::Mlx(_) => None,
            Self::Llama(d) => Some(d.cells),
        }
    }
    pub fn block_tokens(&self) -> u64 {
        match self {
            Self::Mlx(d) => d.block_tokens(),
            Self::Llama(_) => 1,
        }
    }
    pub fn bytes_per_token(&self) -> u64 {
        match self {
            Self::Mlx(d) => d.bytes_per_token(),
            Self::Llama(d) => d.bpt,
        }
    }
    /// The process that holds the model.
    pub fn process(&self) -> u32 {
        match self {
            Self::Mlx(d) => d.process(),
            Self::Llama(d) => d.child.id(),
        }
    }
    pub fn measurements(&self) -> [u64; 4] {
        match self {
            Self::Mlx(d) => d.measurements(),
            Self::Llama(d) => [d.active, d.live(), 0, d.active],
        }
    }
    pub fn release_unused(&mut self) -> Result<(), String> {
        match self {
            Self::Mlx(d) => d.release_unused(),
            Self::Llama(_) => Ok(()),
        }
    }
    pub fn render(&mut self, m: &[(String, String)]) -> Result<Vec<u32>, String> {
        match self {
            Self::Mlx(d) => d.render(m),
            Self::Llama(d) => d.call(json!(["render", m])),
        }
    }
    pub fn decode(&mut self, t: &[u32]) -> Result<String, String> {
        match self {
            Self::Mlx(d) => d.decode(t),
            Self::Llama(d) => d.call(json!(["decode", t])),
        }
    }
    pub fn insert_sampled(
        &mut self,
        g: u64,
        id: u64,
        p: &[u32],
        n: u64,
        s: (f32, f32),
        stop: bool,
    ) -> Result<(), String> {
        match self {
            Self::Mlx(d) => d.insert_sampled(g, id, p, n, s, stop),
            Self::Llama(d) => {
                let stop = if stop { Stop::Model } else { Stop::Never };
                d.add(g, id, p, n, s, stop)
            }
        }
    }
    /// Like `insert_sampled`, with end tokens chosen by the caller.
    pub fn insert_until(
        &mut self,
        g: u64,
        id: u64,
        p: &[u32],
        n: u64,
        s: (f32, f32),
        ends: Vec<u32>,
    ) -> Result<(), String> {
        match self {
            Self::Mlx(d) => d.insert_until(g, id, p, n, s, json!(ends)),
            Self::Llama(d) => d.add(g, id, p, n, s, Stop::Tokens(ends)),
        }
    }
    /// The tokens that end a reply of this model.
    pub fn end_tokens(&mut self) -> Result<Vec<u32>, String> {
        match self {
            Self::Mlx(d) => d.end_tokens(),
            Self::Llama(d) => d.call(json!(["ends"])),
        }
    }
}
impl Backend for Runtime {
    fn memory(&self) -> (u64, u64) {
        match self {
            Self::Mlx(d) => d.memory(),
            Self::Llama(d) => d.memory(),
        }
    }
    fn reusable(&self) -> u64 {
        self.measurements()[2]
    }
    fn peak_seen(&self) -> u64 {
        self.measurements()[3]
    }
    fn release_unused(&mut self) -> Result<(), String> {
        Runtime::release_unused(self)
    }
    fn is_alive(&self) -> bool {
        match self {
            Self::Mlx(d) => d.is_alive(),
            Self::Llama(d) => d.is_alive(),
        }
    }
    fn destroy(&mut self, g: u64, ids: &[u64]) -> Result<(), String> {
        match self {
            Self::Mlx(d) => d.destroy(g, ids),
            Self::Llama(d) => d.destroy(g, ids),
        }
    }
    fn insert(&mut self, g: u64, id: u64, p: &[u32], n: u64) -> Result<(), String> {
        self.insert_sampled(g, id, p, n, (0., 1.), false)
    }
    fn step(&mut self, g: u64, c: u64) -> Result<Vec<Advance>, String> {
        match self {
            Self::Mlx(d) => d.step(g, c),
            Self::Llama(d) => d.step(g, c),
        }
    }
    fn remove(&mut self, g: u64, id: u64) -> Result<(), String> {
        match self {
            Self::Mlx(d) => d.remove(g, id),
            Self::Llama(d) => d.remove(g, id),
        }
    }
}
// The optional Python package supplies the native ABI and a sandboxed template renderer.
// All scheduling and per-request progression live in Rust.
const BINDING: &str = r#"
import ctypes as c, json, sys, os
from jinja2.sandbox import ImmutableSandboxedEnvironment
from llama_cpp import llama_cpp as L
import re, llama_cpp
if llama_cpp.__version__!='0.3.38':raise ImportError()
buffers=[]
@L.llama_log_callback
def capture(level,raw,data):
    if raw and b'buffer size' in raw:
        m=re.search(rb'(\w+) buffer size\s*=\s*([0-9.]+) MiB',raw)
        if m:buffers.append((m[1],round(float(m[2])*1048576)))
L.llama_log_set(capture,None)
L.llama_backend_init()
ctx=None
samplers={}
def meta(key,default=None):
    n=L.llama_model_meta_val_str(model,key.encode(),None,0)
    if n<0:return default
    buf=c.create_string_buffer(n+1)
    L.llama_model_meta_val_str(model,key.encode(),buf,n+1)
    return buf.value.decode()
def piece(t):
    if not 0<=t<vocab_size or L.llama_vocab_is_eog(vocab,t):return b''
    b=c.create_string_buffer(64)
    n=L.llama_token_to_piece(vocab,t,b,len(b),0,False)
    if n<0:
        b=c.create_string_buffer(-n)
        n=L.llama_token_to_piece(vocab,t,b,len(b),0,False)
    if n<0:raise ValueError()
    return b.raw[:n]
def run(op,*args):
    global model,vocab,vocab_size,template,bos,eos,ctx,batch
    if op=='open':
        p=L.llama_model_default_params()
        devices=(c.c_void_p*1)()
        p.devices=c.addressof(devices)
        p.n_gpu_layers=0
        p.split_mode=L.LLAMA_SPLIT_MODE_NONE
        model=L.llama_model_load_from_file(os.fsencode(args[0]),p)
        if not model or not L.llama_model_has_decoder(model) or L.llama_model_has_encoder(model) or L.llama_model_is_recurrent(model) or L.llama_model_is_hybrid(model): raise ValueError()
        vocab=L.llama_model_get_vocab(model)
        vocab_size=L.llama_vocab_n_tokens(vocab)
        bos,eos=L.llama_vocab_bos(vocab),L.llama_vocab_eos(vocab)
        env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols'])
        def reject(msg):raise ValueError()
        env.globals['raise_exception']=reject
        template=env.from_string(L.llama_model_chat_template(model,None).decode())
        arch=meta('general.architecture')
        num=lambda k,d=None:int(meta(arch+'.'+k,d))
        heads=num('attention.head_count')
        width=num('embedding_length')//heads
        bpt=2*num('block_count')*num('attention.head_count_kv',heads)*(num('attention.key_length',width)+num('attention.value_length',width))
        return L.llama_model_n_ctx_train(model),bpt,vocab_size
    if op=='allocate':
        if ctx:
            L.llama_batch_ext_free(batch)
            L.llama_free(ctx)
            ctx=None
        buffers.clear()
        p=L.llama_context_default_params()
        p.n_ctx=args[0]
        p.n_batch=p.n_ubatch=512
        p.n_seq_max=p.n_outputs_max=64
        p.kv_unified=p.swa_full=True
        p.n_threads=p.n_threads_batch=min(4,os.cpu_count() or 1)
        ctx=L.llama_init_from_model(model,p)
        if not ctx:raise MemoryError()
        batch=L.llama_batch_ext_init(ctx)
        if not batch:raise MemoryError()
        sizes=[n for k,n in buffers if k==b'KV']
        return L.llama_n_ctx(ctx),sum(sizes),len(sizes),sum(n for k,n in buffers if k!=b'KV')
    if op=='render':
        special=lambda t:L.llama_vocab_get_text(vocab,t).decode() if t>=0 else ''
        text=template.render(messages=[dict(role=r,content=s) for r,s in args[0]],add_generation_prompt=True,bos_token=special(bos),eos_token=special(eos)).encode()
        tokens=(L.llama_token*(len(text)+16))()
        n=L.llama_tokenize(vocab,text,len(text),tokens,len(tokens),False,True)
        if n<0:
            tokens=(L.llama_token*(-n))()
            n=L.llama_tokenize(vocab,text,len(text),tokens,len(tokens),False,True)
        if n<0:raise ValueError()
        out=list(tokens[:n])
        if bos>=0 and L.llama_vocab_get_add_bos(vocab) and out[:1]!=[bos]:out.insert(0,bos)
        return out
    if op=='ends':return [t for t in range(vocab_size) if L.llama_vocab_is_eog(vocab,t)]
    if op=='decode':return b''.join(map(piece,args[0])).decode(errors='replace')
    if op=='start':
        seq,(temp,top_p)=args
        chain=L.llama_sampler_chain_init(L.llama_sampler_chain_default_params())
        if temp<0.0001:
            L.llama_sampler_chain_add(chain,L.llama_sampler_init_greedy())
        else:
            if top_p<1:L.llama_sampler_chain_add(chain,L.llama_sampler_init_top_p(top_p,1))
            L.llama_sampler_chain_add(chain,L.llama_sampler_init_temp(temp))
            L.llama_sampler_chain_add(chain,L.llama_sampler_init_dist(L.LLAMA_DEFAULT_SEED))
        samplers[seq]=chain
    if op=='remove':
        seq=args[0]
        if not L.llama_memory_seq_rm(L.llama_get_memory(ctx),seq,-1,-1):raise RuntimeError()
        L.llama_sampler_free(samplers.pop(seq))
    if op=='step':
        picks={}
        wanted={}
        def flush():
            status=L.llama_process(ctx,L.LLAMA_PROCESS_TYPE_DECODE,batch)
            if status in (1,-2):raise MemoryError()
            if status==-3:raise ConnectionError()
            if status!=0:raise RuntimeError()
            for seq,index in wanted.items():
                t=L.llama_sampler_sample(samplers[seq],ctx,index)
                if not 0<=t<vocab_size:raise ValueError()
                picks[seq]=[t,bool(L.llama_vocab_is_eog(vocab,t))]
            wanted.clear()
            L.llama_batch_ext_clear(batch)
        L.llama_batch_ext_clear(batch)
        count=0
        for _,seq,pos,ts,want,_ in args[0]:
            for off,t in enumerate(ts):
                if count==512:
                    flush()
                    count=0
                idx=L.llama_batch_ext_add_token(batch,seq,t)
                if idx<0:raise ValueError()
                L.llama_batch_ext_set_pos(batch,idx,c.byref(L.llama_pos(pos+off)))
                count+=1
                if want and off+1==len(ts):
                    L.llama_batch_ext_set_output_logits(batch,idx,True)
                    wanted[seq]=idx
        if count:flush()
        return picks
for line in sys.stdin:
    try: print(json.dumps(run(*json.loads(line))))
    except Exception as e: print(json.dumps(dict(error=type(e).__name__)))
"#;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rounded_cache_capacity() {
        assert_eq!(capacity(4 << 30, 512 * MIB, 4096).unwrap(), 65536);
        assert!(capacity(1 << 30, 512 * MIB, 4096).is_err());
        assert!(capacity(4 << 30, 512 * MIB, 0).is_err());
    }
    #[test]
    fn local_gguf() {
        let Ok(path) = std::env::var("LLAMA_MODEL") else {
            return;
        };
        let mut d = Llama::load(path.as_ref(), 4 << 30).unwrap();
        let p: Vec<u32> = d.call(json!(["render", [["user", "Hi"]]])).unwrap();
        assert!(!p.is_empty());
        d.insert(1, 1, &p, 4).unwrap();
        d.insert(1, 2, &p, 4).unwrap();
        let first = d.step(1, 512).unwrap();
        assert_eq!(first[0].tokens, first[1].tokens);
        d.remove(1, 2).unwrap();
        let next = d.step(1, 512).unwrap();
        assert_eq!(next.len(), 1);
        d.remove(1, 1).unwrap();
        d.insert(2, 3, &p, 4).unwrap();
        assert_eq!(d.step(2, 512).unwrap()[0].tokens, first[0].tokens);
        d.remove(2, 3).unwrap();
    }
}
