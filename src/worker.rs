//! Version 1 worker. The engine owns scheduling. Tokenization and input run
//! on a bounded reader thread. The MLX session serializes device operations.
use crate::{
    engine::{Advance, Backend, Engine, Fake, StopFilter},
    mlx::MlxBackend,
    platform::{self, Level, Platform},
    policy::{Class, Config, Pressure},
    protocol::{
        Message::{self, *},
        receive, send,
    },
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io,
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};
type Shared = Arc<Mutex<MlxBackend>>;
enum Device {
    Sim(Fake),
    Real(Shared, BTreeMap<u64, (f32, f32)>),
}
impl Backend for Device {
    fn insert(&mut self, g: u64, id: u64, p: &[u32], n: u64) -> Result<(), String> {
        match self {
            Self::Sim(d) => d.insert(g, id, p, n),
            Self::Real(d, options) => d.lock().unwrap().insert_sampled(
                g,
                id,
                p,
                n,
                options.remove(&id).unwrap_or((0., 1.)),
                true,
            ),
        }
    }
    fn step(&mut self, g: u64, c: u64) -> Result<Vec<Advance>, String> {
        match self {
            Self::Sim(d) => d.step(g, c),
            Self::Real(d, _) => d.lock().unwrap().step(g, c),
        }
    }
    fn remove(&mut self, g: u64, id: u64) -> Result<(), String> {
        match self {
            Self::Sim(d) => d.remove(g, id),
            Self::Real(d, _) => d.lock().unwrap().remove(g, id),
        }
    }
    fn memory(&self) -> (u64, u64) {
        match self {
            Self::Sim(d) => d.memory(),
            Self::Real(d, _) => d.lock().unwrap().memory(),
        }
    }
}
fn emit(m: Message) -> io::Result<()> {
    send(io::stdout().lock(), m)
}
fn state(s: &str, why: &str) -> Message {
    State {
        state: s.into(),
        reason: why.into(),
    }
}
fn fail(id: String, code: &str, reason: Option<String>) -> Message {
    Failed {
        request_id: id,
        code: code.into(),
        reason,
        message: code.into(),
        param: None,
    }
}
struct Stream {
    id: String,
    prompt: u64,
    tokens: Vec<u32>,
    shown: usize,
    filter: StopFilter,
    stopped: bool,
}
fn sampling_params(v: &Value) -> Option<(f32, f32)> {
    let t = v.get("temperature").map_or(Some(0.), Value::as_f64)?;
    let p = v.get("top_p").map_or(Some(1.), Value::as_f64)?;
    (t >= 0. && t <= f32::MAX as f64 && p > 0. && p <= 1.).then_some((t as f32, p as f32))
}
fn class(s: &str) -> Option<Class> {
    serde_json::from_value(json!(s)).ok()
}
fn reply(call_id: String, generation: u64, error: Option<&str>) -> Message {
    Reply {
        call_id,
        generation: Some(generation),
        error: error.map(String::from),
        message: String::new(),
        projected: Default::default(),
        blockers: vec![],
    }
}
fn limit(v: &Value, k: &str, default: u64) -> u64 {
    v[k].as_u64().filter(|n| *n > 0).unwrap_or(default)
}
pub fn run() -> io::Result<()> {
    if !matches!(receive(io::stdin())?, Hello) {
        return Err(io::Error::other("expected hello"));
    }
    emit(Hello)?;
    let Load {
        model,
        budgets,
        limits,
    } = receive(io::stdin())?
    else {
        return Err(io::Error::other("expected load"));
    };
    emit(state("loading", ""))?;
    let mut cfg = Config {
        max_active: limit(&limits, "max_active", 8) as usize,
        max_groups: limit(&limits, "max_groups", 3) as usize,
        max_waiting: limit(&limits, "queue_requests", 32) as usize,
        max_per_client: limit(&limits, "queue_requests_per_client", 8) as usize,
        max_waiting_tokens: limit(&limits, "queue_prompt_tokens", 131072),
        ..Default::default()
    };
    if let Some(b) = budgets.and_then(|b| b.values().min().copied()) {
        cfg.budget = b
    }
    let mut context = 32768;
    let mut real = None;
    let device = match model.backend.as_str() {
        "fake" => Device::Sim(Fake::default()),
        "mlx" => {
            let margin = cfg.budget.div_ceil(10).max(384 << 20);
            let room = cfg
                .budget
                .saturating_sub(margin.saturating_add(cfg.temporary));
            let d = match MlxBackend::load(model.path.as_ref(), room) {
                Ok(d) => d,
                Err(e) => return emit(state("failed", &e)),
            };
            context = d.context();
            cfg.baseline = d.memory().0;
            cfg.bytes_per_token = d.bytes_per_token();
            cfg.block = d.block_tokens();
            let d = Arc::new(Mutex::new(d));
            real = Some(d.clone());
            Device::Real(d, BTreeMap::new())
        }
        _ => return emit(state("failed", "unknown backend")),
    };
    if !crate::policy::fits(&cfg, &[], cfg.baseline, 0) {
        return emit(state("failed", "unsafe budget"));
    }
    let baseline = cfg.baseline;
    let bpt = cfg.bytes_per_token;
    emit(Ready {
        model: json!({"alias":model.alias,"context_tokens":context,"geometry":{"layout":"dense","bytes_per_token":bpt,"block_tokens":cfg.block,"pool":"unified"}}),
    })?;
    let mut engine = Engine::new(device, cfg);
    engine.context = context;
    let (tx, rx) = mpsc::sync_channel(8);
    let tokenizer = real.clone();
    thread::spawn(move || {
        while let Ok(msg) = receive(io::stdin()) {
            let prompt = if let Submit { ref messages, .. } = msg {
                if messages.is_empty()
                    || messages
                        .iter()
                        .any(|m| !matches!(m.role.as_str(), "user" | "assistant" | "system"))
                {
                    Err("invalid chat".into())
                } else if let Some(d) = &tokenizer {
                    d.lock().unwrap().render(
                        &messages
                            .iter()
                            .map(|m| (m.role.clone(), m.content.clone()))
                            .collect::<Vec<_>>(),
                    )
                } else {
                    Ok(messages
                        .iter()
                        .flat_map(|m| m.content.bytes().map(u32::from))
                        .collect())
                }
            } else {
                Ok(vec![])
            };
            if tx.send((msg, prompt)).is_err() {
                break;
            }
        }
    });
    let start = Instant::now();
    let mut heartbeat = None;
    let mut recovery = crate::policy::Recovery::default();
    let mut trial = false;
    let mut missing = vec![];
    let total = platform::physical_bytes();
    let mut available = None;
    let mut generation = 0;
    let mut seq = 0;
    let mut streams = BTreeMap::<u64, Stream>::new();
    let mut deadline = None;
    let mut mac = platform::Mac::default();
    let mut versions = BTreeMap::new();
    let block = engine.layout();
    loop {
        let now = start.elapsed().as_millis() as u64;
        if heartbeat.is_none_or(|t| now >= t + 500) {
            if heartbeat.replace(now).is_some() {
                emit(Heartbeat)?;
            }
            if cfg!(target_os = "macos") && real.is_some() {
                let r = mac.sample();
                let native = match r.level(mac.now_ms()) {
                    Level::Warning => Pressure::Constrained,
                    Level::Critical => Pressure::Critical,
                    Level::Normal => Pressure::Normal,
                };
                missing.clear();
                let stale = r
                    .signal
                    .is_none_or(|(t, _)| mac.now_ms().saturating_sub(t) >= 2000);
                if stale {
                    missing.push("pressure");
                }
                available = r.available;
                let percent = available
                    .zip(total)
                    .and_then(|(a, t)| a.saturating_mul(100).checked_div(t))
                    .map(|x| x.min(100) as u8);
                if percent.is_none() {
                    missing.push("available");
                }
                engine.pressure = recovery.update(
                    now,
                    percent,
                    stale,
                    engine.preview_budget(engine.budget()),
                    native,
                    trial,
                );
                trial = false;
                if matches!(engine.pressure, Pressure::Constrained | Pressure::Critical)
                    && let Some(model) = &real
                {
                    model
                        .lock()
                        .unwrap()
                        .release_unused()
                        .map_err(io::Error::other)?;
                }
            }
        }
        if let Some(end) = deadline {
            if streams.is_empty() {
                return Ok(());
            }
            if now >= end {
                for s in streams.values() {
                    emit(fail(
                        s.id.clone(),
                        "request_canceled",
                        Some("canceled_shutdown".into()),
                    ))?
                }
                return Ok(());
            }
        }
        let wait = if engine.is_idle()
            || engine.pressure == Pressure::Unknown
            || engine.groups().iter().all(|g| engine.paused(g.id)) && engine.waiting().is_empty()
        {
            50
        } else if real.is_some() {
            0
        } else {
            1
        };
        match rx.recv_timeout(Duration::from_millis(wait)) {
            Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
            Err(mpsc::RecvTimeoutError::Timeout) => (),
            Ok((msg, prompt)) => {
                let lookup = |key: &str| {
                    streams
                        .iter()
                        .find_map(|(i, s)| (s.id == key).then_some(*i))
                };
                match msg {
                    Submit {
                        request_id,
                        client_id,
                        service_class,
                        max_output_tokens,
                        stop,
                        sampling,
                        ..
                    } => {
                        if deadline.is_some() {
                            emit(fail(request_id, "draining", None))?
                        } else if lookup(&request_id).is_some() {
                            emit(fail(request_id, "duplicate_request_id", None))?
                        } else if let (Some(c), Ok(p), Some(params)) =
                            (class(&service_class), prompt, sampling_params(&sampling))
                        {
                            seq += 1;
                            if let Device::Real(_, opts) = engine.backend_mut() {
                                opts.insert(seq, params);
                            }
                            streams.insert(
                                seq,
                                Stream {
                                    id: request_id,
                                    prompt: p.len() as u64,
                                    tokens: vec![],
                                    shown: 0,
                                    filter: StopFilter::new(stop),
                                    stopped: false,
                                },
                            );
                            let _ =
                                engine.submit(seq, &client_id, c, p, max_output_tokens.get(), now);
                        } else {
                            emit(fail(request_id, "invalid_request", None))?
                        }
                    }
                    Cancel { request_id, .. } => {
                        if let Some(id) = lookup(&request_id) {
                            engine.cancel(id)
                        }
                    }
                    SetClass {
                        request_id,
                        call_id,
                        service_class,
                    } => {
                        let ok = lookup(&request_id)
                            .zip(class(&service_class))
                            .is_some_and(|(i, c)| engine.set_class(i, c));
                        emit(reply(call_id, generation, (!ok).then_some("invalid_state")))?
                    }
                    PauseGroup {
                        ref call_id,
                        group_id,
                        version,
                    }
                    | ResumeGroup {
                        ref call_id,
                        group_id,
                        version,
                    } => {
                        let v = versions.entry(group_id).or_insert(1);
                        let err = if version != *v {
                            Some("stale_version")
                        } else if engine.pause_group(group_id, matches!(msg, PauseGroup { .. })) {
                            *v += 1;
                            None
                        } else {
                            Some("invalid_state")
                        };
                        emit(reply(call_id.clone(), generation, err))?
                    }
                    PreviewBudget {
                        ref call_id,
                        ref budgets,
                        generation: g,
                    }
                    | ApplyBudget {
                        ref call_id,
                        ref budgets,
                        generation: g,
                    } => {
                        let b = budgets.values().min().copied().unwrap_or(0);
                        let err = if g != generation {
                            Some("stale_version")
                        } else if !engine.preview_budget(b) {
                            Some("unsafe_budget")
                        } else {
                            if matches!(msg, ApplyBudget { .. }) && engine.apply_budget(b) {
                                generation += 1;
                            }
                            None
                        };
                        emit(reply(call_id.clone(), generation, err))?
                    }
                    GetStatus { call_id } => {
                        let mut requests = vec![];
                        let mut groups = vec![];
                        for (g, r) in engine.waiting().iter().map(|r| (None, r)).chain(
                            engine
                                .groups()
                                .iter()
                                .flat_map(|g| g.rows.iter().map(move |r| (Some(g.id), r))),
                        ) {
                            let stream = &streams[&r.id];
                            let state = match g {
                                None => "queued",
                                Some(id) if engine.paused(id) => "paused",
                                _ if stream.tokens.is_empty() => "prefill",
                                _ => "decode",
                            };
                            requests.push(json!({"id":stream.id,"client_id":engine.client(r.id),"service_class":r.class,"state":state,"reason":engine.reason(r.id),"group_id":g,"prompt_tokens":r.prompt,"generated_tokens":stream.tokens.len(),"max_output_tokens":r.reply}));
                        }
                        for g in engine.groups() {
                            let charge = block.price(g.rows.iter().map(|r| r.positions()));
                            groups.push(json!({"id":g.id,"service_class":g.rows[0].class,"version":versions.get(&g.id).copied().unwrap_or(1),"paused":engine.paused(g.id),"request_ids":g.rows.iter().map(|r|&streams[&r.id].id).collect::<Vec<_>>(),"reserved":{"unified":charge.positions.saturating_mul(bpt)},"padding_percent":100.*charge.wasted as f64/charge.positions.max(1) as f64}));
                        }
                        let state = if deadline.is_some() {
                            "draining"
                        } else {
                            match engine.pressure {
                                Pressure::Critical => "critical",
                                Pressure::Normal => "ready",
                                _ => "constrained",
                            }
                        };
                        let pressure = if engine.pressure == Pressure::Trial {
                            Pressure::Constrained
                        } else {
                            engine.pressure
                        };
                        let source =
                            if cfg!(target_os = "macos") && real.is_some() && missing.is_empty() {
                                "native"
                            } else {
                                "estimated"
                            };
                        emit(Status {
                            call_id,
                            report: json!({
                            "state":state,"state_reason":"","model":model.alias,"generation":generation,
                            "pressure":pressure,"pressure_source":source,"missing_sensors":missing,
                            "requests":requests,"groups":groups,
                            "pools":[{"id":"unified","kind":"unified","total":total.unwrap_or(engine.budget()),"budget":engine.budget(),"baseline":baseline,"in_use":engine.memory().0,"reserved":engine.reserved_positions().saturating_mul(bpt),"available":available}]
                            }),
                        })?
                    }
                    Drain { grace_s } => {
                        deadline = Some(now.saturating_add((grace_s * 1000.) as u64));
                        emit(state("draining", ""))?
                    }
                    _ => return Err(io::Error::other("unexpected message direction or state")),
                }
            }
        }
        let events = engine.tick(now);
        let fatal = events.iter().any(|e| e.kind == "failed_device");
        for e in events {
            let Some(s) = streams.get_mut(&e.id) else {
                continue;
            };
            let request_id = s.id.clone();
            match e.kind.as_str() {
                "queued" => emit(Queued {
                    request_id,
                    prompt_tokens: s.prompt,
                    reason: engine
                        .reason(e.id)
                        .and_then(|r| serde_json::to_value(r).ok())
                        .and_then(|v| v.as_str().map(String::from))
                        .filter(|r| r.starts_with("wait_")),
                })?,
                "admitted" => {
                    trial |= engine.pressure == Pressure::Trial;
                    let joined = engine.reason(e.id) == Some(crate::policy::Reason::AdmittedJoin);
                    emit(Admitted {
                        request_id,
                        prompt_tokens: s.prompt,
                        reason: if joined {
                            "admitted_join"
                        } else {
                            "admitted_new_group"
                        }
                        .into(),
                    })?
                }
                "chunk" => (),
                "delta" => {
                    s.tokens.extend(e.tokens);
                    let full = if let Some(d) = &real {
                        d.lock()
                            .unwrap()
                            .decode(&s.tokens)
                            .map_err(io::Error::other)?
                    } else {
                        "x".repeat(s.tokens.len())
                    };
                    let stable = full.trim_end_matches('\u{fffd}');
                    if let Some(new) = stable.get(s.shown..) {
                        let (text, done) = s.filter.push(new);
                        s.shown = stable.len();
                        if !text.is_empty() {
                            emit(Delta {
                                request_id,
                                text,
                                completion_tokens: s.tokens.len() as u64,
                            })?
                        }
                        if done {
                            s.stopped = true;
                            engine.stop(e.id);
                        }
                    }
                }
                "stop" | "length" => {
                    let text = s.filter.flush();
                    if !text.is_empty() {
                        emit(Delta {
                            request_id: request_id.clone(),
                            text,
                            completion_tokens: s.tokens.len() as u64,
                        })?
                    }
                    emit(Finished {
                        request_id,
                        finish_reason: if s.stopped { "stop".into() } else { e.kind },
                        usage: json!({"prompt_tokens":s.prompt,"completion_tokens":s.tokens.len()}),
                    })?;
                    if let Device::Real(_, opts) = engine.backend_mut() {
                        opts.remove(&e.id);
                    }
                    streams.remove(&e.id);
                }
                k => {
                    let code = match k {
                        "reject_pressure" => "critical_pressure",
                        "reject_budget" => "budget_exceeded",
                        "reject_context" => "context_exceeded",
                        "reject_queue_full" => "queue_full",
                        "expired" => "queue_expired",
                        c if c.starts_with("canceled") => "request_canceled",
                        _ => "engine_error",
                    };
                    emit(fail(
                        request_id,
                        code,
                        (k != "reject_pressure").then_some(e.kind),
                    ))?;
                    if let Device::Real(_, opts) = engine.backend_mut() {
                        opts.remove(&e.id);
                    }
                    streams.remove(&e.id);
                }
            }
        }
        if fatal {
            return Err(io::Error::other("backend stopped"));
        }
    }
}
