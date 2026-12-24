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
    Real(Shared),
}
impl Backend for Device {
    fn insert(&mut self, g: u64, id: u64, p: &[u32], n: u64) -> Result<(), String> {
        match self {
            Self::Sim(d) => d.insert(g, id, p, n),
            Self::Real(d) => d
                .lock()
                .unwrap()
                .insert_sampled(g, id, p, n, (0., 1.), true),
        }
    }
    fn step(&mut self, g: u64, c: u64) -> Result<Vec<Advance>, String> {
        match self {
            Self::Sim(d) => d.step(g, c),
            Self::Real(d) => d.lock().unwrap().step(g, c),
        }
    }
    fn remove(&mut self, g: u64, id: u64) -> Result<(), String> {
        match self {
            Self::Sim(d) => d.remove(g, id),
            Self::Real(d) => d.lock().unwrap().remove(g, id),
        }
    }
    fn memory(&self) -> (u64, u64) {
        match self {
            Self::Sim(d) => d.memory(),
            Self::Real(d) => d.lock().unwrap().memory(),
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
            cfg.bytes_per_token = limit(&limits, "bytes_per_token", 57344);
            let d = Arc::new(Mutex::new(d));
            real = Some(d.clone());
            Device::Real(d)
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
        let wait = if engine.is_idle() {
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
                        } else if sampling["temperature"].as_f64().unwrap_or(0.) != 0. {
                            emit(fail(request_id, "unsupported_field", None))?
                        } else if let (Some(c), Ok(p)) = (class(&service_class), prompt) {
                            seq += 1;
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
                    GetStatus { call_id } => emit(Status {
                        call_id,
                        report: json!({"state":if deadline.is_some(){"draining"}else{"ready"},"state_reason":"","model":model.alias,"generation":generation,"pressure":if engine.pressure==Pressure::Trial{Pressure::Constrained}else{engine.pressure},"pressure_source":if cfg!(target_os="macos")&&real.is_some()&&missing.is_empty(){"native"}else{"estimated"},"missing_sensors":missing,"pools":[{"id":"unified","kind":"unified","total":total.unwrap_or(engine.budget()),"budget":engine.budget(),"baseline":baseline,"in_use":engine.memory().0,"reserved":engine.reserved_positions().saturating_mul(bpt),"available":available}]}),
                    })?,
                    Drain { grace_s } => {
                        deadline = Some(now.saturating_add((grace_s * 1000.) as u64));
                        emit(state("draining", ""))?
                    }
                    _ => return Err(io::Error::other("unexpected message direction or state")),
                }
            }
        }
        for e in engine.tick(now) {
            let Some(s) = streams.get_mut(&e.id) else {
                continue;
            };
            let request_id = s.id.clone();
            match e.kind.as_str() {
                "queued" => emit(Queued {
                    request_id,
                    prompt_tokens: s.prompt,
                    reason: None,
                })?,
                "admitted" => {
                    trial |= engine.pressure == Pressure::Trial;
                    let joined = engine
                        .groups()
                        .iter()
                        .any(|g| g.rows.iter().skip(1).any(|r| r.id == e.id));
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
                    streams.remove(&e.id);
                }
            }
        }
    }
}
