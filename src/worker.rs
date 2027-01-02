//! Version 1 worker. The engine owns scheduling. Tokenization and input run
//! on separate threads. The MLX session serializes device operations.
use crate::{
    engine::{Advance, Backend, Engine, Fake, StopFilter},
    llama::Runtime,
    platform::{self, Level, Platform},
    policy::{Class, Config, Pressure},
    protocol::{
        Message::{self, *},
        send,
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
type Shared = Arc<Mutex<Runtime>>;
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
    fn reusable(&self) -> u64 {
        match self {
            Self::Sim(d) => d.reusable(),
            Self::Real(d, _) => d.lock().unwrap().reusable(),
        }
    }
    fn peak_seen(&self) -> u64 {
        match self {
            Self::Sim(d) => d.peak_seen(),
            Self::Real(d, _) => d.lock().unwrap().peak_seen(),
        }
    }
    fn release_unused(&mut self) -> Result<(), String> {
        match self {
            Self::Sim(d) => d.release_unused(),
            Self::Real(d, _) => d.lock().unwrap().release_unused(),
        }
    }
    fn is_alive(&self) -> bool {
        match self {
            Self::Sim(d) => d.is_alive(),
            Self::Real(d, _) => d.lock().unwrap().is_alive(),
        }
    }
    fn destroy(&mut self, g: u64, ids: &[u64]) -> Result<(), String> {
        match self {
            Self::Sim(d) => d.destroy(g, ids),
            Self::Real(d, _) => d.lock().unwrap().destroy(g, ids),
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
    admitted: Option<&'static str>,
}
fn sampling_params(v: &Value) -> Option<(f32, f32)> {
    let t = v.get("temperature").map_or(Some(0.), Value::as_f64)?;
    let p = v.get("top_p").map_or(Some(1.), Value::as_f64)?;
    (t >= 0. && t <= f32::MAX as f64 && p > 0. && p <= 1.).then_some((t as f32, p as f32))
}
fn class(s: &str) -> Option<Class> {
    serde_json::from_value(json!(s)).ok()
}
mod intake;
fn refused(reason: &str) -> ! {
    let _ = emit(state("failed", reason));
    std::process::exit(3)
}
fn limit(v: &Value, k: &str, default: u64) -> u64 {
    v[k].as_u64().filter(|n| *n > 0).unwrap_or(default)
}
/// What was added to the decoded reply. An unfinished character at its end is held back.
pub fn new_text<'a>(full: &'a str, shown: &mut usize) -> Option<&'a str> {
    let stable = full.trim_end_matches('\u{fffd}');
    let new = stable.get(*shown..)?;
    *shown = stable.len();
    Some(new)
}
pub fn run() -> io::Result<()> {
    let intake = Arc::new(intake::Intake::default());
    let (tx, rx) = mpsc::channel();
    let jobs = intake.start(tx.clone());
    let Load {
        model,
        budgets,
        limits,
        victim_order,
    } = rx.recv().map_err(io::Error::other)?.0
    else {
        return Err(io::Error::other("expected load"));
    };
    emit(state("loading", ""))?;
    let mut cfg = Config {
        max_padding_percent: limits["max_padding_percent"]
            .as_u64()
            .unwrap_or(25)
            .min(100),
        comfort_percent: limit(&limits, "comfort_percent", 85).min(100),
        protect_after_bypasses: limit(&limits, "protect_after_bypasses", 8),
        timeout_ms: [
            ("interactive", 30.),
            ("normal", 120.),
            ("background", 1800.),
        ]
        .map(|(key, default)| {
            (1000. * limits["queue_timeout_s"][key].as_f64().unwrap_or(default)) as u64
        }),
        max_active: limit(&limits, "max_active", 8) as usize,
        max_groups: limit(&limits, "max_groups", 3) as usize,
        max_waiting: limit(&limits, "queue_requests", 32) as usize,
        max_per_client: limit(&limits, "queue_requests_per_client", 8) as usize,
        max_waiting_tokens: limit(&limits, "queue_prompt_tokens", 131072),
        ..Default::default()
    };
    cfg.chunk = limit(&limits, "chunk_tokens", 256);
    cfg.constrained_chunk = limit(&limits, "constrained_chunk_tokens", 64);
    cfg.reserve_tokens = limit(&limits, "reserve_prompt_tokens", 2048).saturating_add(limit(
        &limits,
        "reserve_output_tokens",
        512,
    ));
    cfg.budget = crate::budgets::unified(model.backend == "fake", budgets.as_ref())
        .unwrap_or_else(|e| refused(&e));
    let mut context = 32768;
    let mut real = None;
    let load_trace = if model.backend == "fake" && std::env::var_os("ENGINE_FAKE_GPU").is_some() {
        std::env::var_os("ENGINE_FAKE_ROOT").and_then(|root| {
            let mut options = std::fs::OpenOptions::new();
            options.create(true).append(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.custom_flags(libc::O_NOFOLLOW);
            }
            options
                .open(std::path::PathBuf::from(root).join("loads"))
                .ok()
        })
    } else {
        None
    };
    if let Some(mut trace) = load_trace {
        use std::io::Write;
        writeln!(trace, "start {}", model.alias)?;
        let ms = std::env::var("ENGINE_FAKE_STEP_S")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.);
        std::thread::sleep(Duration::from_millis(((20000. * ms) as u64).min(2000)));
        writeln!(trace, "end {}", model.alias)?;
    }
    let device = match model.backend.as_str() {
        "fake" => {
            cfg.baseline = 1024 * crate::memory::MIB;
            cfg.temporary = 256 * crate::memory::MIB;
            let mut device = Fake::default();
            device.spike = cfg.baseline;
            device.bytes_per_token = cfg.bytes_per_token;
            Device::Sim(device)
        }
        "mlx" | "llamacpp" => {
            cfg.calibration =
                Some(crate::calibration::find(&model).unwrap_or_else(|e| refused(&e)));
            crate::budgets::check_load_peak(&model, cfg.budget).unwrap_or_else(|e| refused(&e));
            let mut d = Runtime::load(&model, cfg.budget).unwrap_or_else(|_| {
                refused("Could not load the model. Check files and backend installation.")
            });
            crate::budgets::warm_up(&mut d, cfg.chunk)
                .unwrap_or_else(|_| refused("Model warm-up failed."));
            context = d.context();
            cfg.reserve_tokens = cfg.reserve_tokens.min(context);
            cfg.baseline = d.memory().0;
            cfg.bytes_per_token = d.bytes_per_token();
            cfg.block = d.block_tokens();
            cfg.cells = d.cells();
            if cfg.cells.is_some() {
                cfg.max_active = cfg.max_active.min(64);
            }
            let d = Arc::new(Mutex::new(d));
            real = Some(d.clone());
            Device::Real(d, BTreeMap::new())
        }
        _ => refused("Unknown backend."),
    };
    let bpt = cfg.bytes_per_token;
    let block_tokens = cfg.block;
    let cells = cfg.cells;
    let pool_id = if cells.is_some() {
        "cells:unified"
    } else {
        "unified"
    };
    let layout = if cells.is_some() { "cells" } else { "dense" };
    let installed_revision =
        crate::catalog::installed_revision(model.path.as_ref(), &model.alias, &model.backend);
    // The processes of this worker count too, also the one that holds the model.
    let model_process = real.as_ref().map(|d| d.lock().unwrap().process());
    let footprint =
        |own: Option<u64>| Some(own?.saturating_add(platform::footprint_of(model_process?)?));
    let mut engine = Engine::new(device, cfg);
    if let Some(bytes) = footprint(platform::footprint()) {
        engine.note_footprint(bytes);
    }
    engine.set_baseline();
    let baseline = engine.baseline();
    if !engine.preview_budget(engine.budget()) {
        refused("Unsafe budget.");
    }
    engine.context = context;
    assert!(engine.set_victim_order(victim_order));
    intake.tokenize(jobs, tx, real.clone());
    emit(Ready {
        model: json!({"alias":model.alias,"context_tokens":context,"geometry":{"layout":layout,"bytes_per_token":bpt,"block_tokens":block_tokens,"pool":pool_id}}),
    })?;
    emit(state("ready", ""))?;
    let start = Instant::now();
    let mut reading = None;
    let mut recovery = crate::policy::Recovery::default();
    let mut trial = false;
    let mut missing = vec![];
    let total = if real.is_none() {
        Some(24_u64 << 30)
    } else {
        platform::physical_bytes()
    };
    let mut available = None;
    let mut generation = limits["generation"].as_u64().unwrap_or(1);
    let mut versions = BTreeMap::<u64, (Vec<u64>, u64)>::new();
    let mut next_version = rand::random::<u32>() as u64 + 1;
    let mut seq = 0;
    let mut streams = BTreeMap::<u64, Stream>::new();
    let mut deadline = None;
    let mut mac = platform::Native::default();

    // Tests write a pressure level there. With a real model, everything else is still measured.
    let simulation = std::env::var_os("ENGINE_FAKE_ROOT")
        .map(|root| std::path::PathBuf::from(root).join("pressure"));
    let delay = std::env::var("ENGINE_FAKE_STEP_S")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .map(|s| (1000. * s) as u64)
        .unwrap_or(1)
        .clamp(1, 1000);
    let block = engine.layout();
    loop {
        let now = start.elapsed().as_millis() as u64;
        // Only one trial may start before memory is read again.
        let overrun = engine.pressure == Pressure::Normal && !engine.within_budget();
        if trial || overrun || engine.needs_reading() || reading.is_none_or(|t| now >= t + 250) {
            reading = Some(now);
            if real.is_some() || simulation.is_some() {
                let word = simulation
                    .as_ref()
                    .map(|path| std::fs::read_to_string(path).unwrap_or_default());
                let level = match word.as_deref().map(str::trim) {
                    Some("normal") => Some(Level::Normal),
                    Some("warning") => Some(Level::Warning),
                    Some("critical") => Some(Level::Critical),
                    _ => None,
                };
                let r = if real.is_some() {
                    let mut measured = mac.sample();
                    if let Some(level) = level.filter(|l| *l != Level::Normal) {
                        measured.signal = Some((mac.now_ms(), level));
                    } else if word.is_some_and(|w| w.trim() == "stop") {
                        measured.signal = None;
                    }
                    measured
                } else {
                    platform::Reading {
                        footprint: None,
                        available: Some(12u64 << 30),
                        signal: level.map(|l| (mac.now_ms(), l)),
                    }
                };
                missing.clear();
                if let Some(bytes) = footprint(r.footprint) {
                    engine.note_footprint(bytes);
                } else if real.is_some() {
                    missing.push("process_memory");
                }
                let native = match r.level(mac.now_ms()) {
                    _ if engine.take_allocation_failure() => Pressure::Critical,
                    Level::Warning => Pressure::Constrained,
                    Level::Critical => Pressure::Critical,
                    Level::Normal => Pressure::Normal,
                };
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
                let previous = engine.pressure;
                engine.pressure =
                    recovery.update(now, percent, stale, engine.within_budget(), native, trial);
                engine.pressure_sample(now, percent, false);
                if let Some((t, Level::Critical)) = r.signal {
                    engine.native_signal(now.saturating_sub(mac.now_ms().saturating_sub(t)));
                }
                if engine.pressure.level() != previous.level() && deadline.is_none() {
                    emit(state(
                        match engine.pressure.level() {
                            Pressure::Normal => "ready",
                            Pressure::Critical => "critical",
                            _ => "constrained",
                        },
                        "",
                    ))?;
                }
                trial = false;
                if matches!(
                    engine.pressure.level(),
                    Pressure::Constrained | Pressure::Critical
                ) {
                    let reusable = engine.backend_mut().reusable() > 0;
                    if reusable {
                        let released = engine.backend_mut().release_unused();
                        released.map_err(io::Error::other)?;
                    }
                    let critical = Pressure::Critical;
                    if reusable && engine.pressure == critical && previous != critical {
                        engine.relieved(now);
                    }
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
            delay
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
                let apply = matches!(msg, ApplyBudget { .. });
                let pause = matches!(msg, PauseGroup { .. });
                match msg {
                    SetClass {
                        request_id,
                        call_id,
                        service_class,
                    } => {
                        let success = lookup(&request_id)
                            .zip(class(&service_class))
                            .is_some_and(|(id, c)| engine.set_class_at(id, c, now));
                        emit(Reply {
                            call_id,
                            error: (!success).then(|| "invalid_state".into()),
                            message: String::new(),
                            projected: Default::default(),
                            generation: None,
                            blockers: vec![],
                        })?
                    }
                    PauseGroup {
                        call_id,
                        group_id,
                        version,
                    }
                    | ResumeGroup {
                        call_id,
                        group_id,
                        version,
                    } => {
                        let error = match versions.get_mut(&group_id) {
                            None => Some("request_not_found".into()),
                            Some((_, n)) if *n != version => Some("stale_version".into()),
                            Some((_, n)) => {
                                if engine.pause_group(group_id, pause) {
                                    next_version += 1;
                                    *n = next_version;
                                    None
                                } else {
                                    Some("request_not_found".into())
                                }
                            }
                        };
                        emit(Reply {
                            call_id,
                            error,
                            message: String::new(),
                            projected: Default::default(),
                            generation: None,
                            blockers: vec![],
                        })?
                    }
                    ApplyBudget {
                        call_id,
                        budgets,
                        generation: expected,
                    }
                    | PreviewBudget {
                        call_id,
                        budgets,
                        generation: expected,
                    } => {
                        let amount = budgets.get("unified").copied().unwrap_or(0);
                        let check = engine.preview(amount);
                        let count = engine.impossible_waiters(amount).len();
                        let message = if count > 0 {
                            format!(
                                "Waiting requests {} because they cannot fit: {count}.",
                                if apply { "ended" } else { "that would end" }
                            )
                        } else {
                            String::new()
                        };
                        let error = if expected == 0 {
                            Some("invalid_state")
                        } else if expected != generation {
                            Some("stale_version")
                        } else if crate::budgets::unified(real.is_none(), Some(&budgets)).is_err() {
                            Some("invalid_request")
                        } else if !check.safe {
                            Some("unsafe_budget")
                        } else if apply && amount != engine.budget() {
                            if engine.apply_budget(amount) {
                                generation += 1;
                                None
                            } else {
                                Some("unsafe_budget")
                            }
                        } else {
                            None
                        };
                        let blockers = check
                            .blockers
                            .iter()
                            .filter_map(|id| streams.get(id).map(|s| s.id.clone()))
                            .collect();
                        emit(Reply {
                            call_id,
                            error: error.map(String::from),
                            message,
                            projected: check
                                .projected_peak
                                .map(|v| [("unified".into(), v)].into())
                                .unwrap_or_default(),
                            generation: Some(generation),
                            blockers,
                        })?
                    }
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
                                    admitted: None,
                                },
                            );
                            let _ =
                                engine.submit(seq, &client_id, c, p, max_output_tokens.get(), now);
                        } else {
                            emit(fail(request_id, "invalid_request", None))?
                        }
                    }
                    Cancel { request_id, reason } => {
                        if let Some(id) = lookup(&request_id) {
                            engine.cancel_with_reason(
                                id,
                                reason.as_deref().unwrap_or("canceled_client"),
                            )
                        }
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
                            requests.push(json!({"id":stream.id,"client_id":engine.client(r.id),"service_class":r.class,"state":state,"reason":stream.admitted.map_or_else(||json!(engine.reason(r.id)),|a|json!(a)),"group_id":g,"prompt_tokens":r.prompt,"generated_tokens":stream.tokens.len(),"max_output_tokens":r.reply}));
                        }
                        for g in engine.groups() {
                            let charge = block.price(g.rows.iter().map(|r| r.positions()));
                            groups.push(json!({"id":g.id,"service_class":g.rows[0].class,"version":versions[&g.id].1,"paused":engine.paused(g.id),"request_ids":g.rows.iter().map(|r|&streams[&r.id].id).collect::<Vec<_>>(),"reserved":{(pool_id):charge.positions.saturating_mul(bpt)},"padding_percent":100.*charge.wasted as f64/charge.positions.max(1) as f64}));
                        }
                        let state = if deadline.is_some() {
                            "draining"
                        } else {
                            match engine.pressure.level() {
                                Pressure::Critical => "critical",
                                Pressure::Normal => "ready",
                                _ => "constrained",
                            }
                        };
                        let pressure = engine.pressure.level();
                        let source = if !platform::estimated_pressure()
                            && real.is_some()
                            && missing.is_empty()
                        {
                            "native"
                        } else {
                            "estimated"
                        };
                        let reserved = engine.reserved_positions().saturating_mul(bpt);
                        let mut pools = json!([{"id":"unified","kind":"unified","total":total.unwrap_or(engine.budget()),"budget":engine.budget(),"baseline":baseline,"in_use":engine.memory().0,"reserved":if cells.is_some(){0}else{reserved},"available":available,"projected_peak":engine.projected_peak()}]);
                        if let Some(count) = cells {
                            let cap = count.saturating_mul(bpt);
                            pools.as_array_mut().unwrap().push(json!({"id":pool_id,"kind":"cells","total":cap,"budget":cap,"baseline":0,"in_use":reserved,"reserved":reserved,"available":cap.saturating_sub(reserved),"projected_peak":reserved}));
                        }
                        emit(Status {
                            call_id,
                            report: json!({
                            "state":state,"state_reason":"","model":model.alias,"backend":model.backend,"installed_revision":installed_revision,"generation":generation,
                            "pressure":pressure,"pressure_source":source,"missing_sensors":missing,
                            "requests":requests,"groups":groups,
                            "pools":pools
                            }),
                        })?
                    }
                    Drain { grace_s } => {
                        let waiting: Vec<_> = engine.waiting().iter().map(|r| r.id).collect();
                        for id in waiting {
                            engine.cancel_with_reason(id, "canceled_shutdown");
                        }
                        deadline = Some(now.saturating_add((grace_s * 1000.) as u64));
                        emit(state("draining", ""))?
                    }
                    _ => return Err(io::Error::other("unexpected message direction or state")),
                }
            }
        }
        let events = engine.tick(now);
        versions.retain(|id, _| engine.groups().iter().any(|g| g.id == *id));
        for g in engine.groups() {
            let rows: Vec<_> = g.rows.iter().map(|r| r.id).collect();
            if versions.get(&g.id).is_none_or(|(old, _)| *old != rows) {
                next_version += 1;
                versions.insert(g.id, (rows, next_version));
            }
        }
        let fatal = engine.is_closed();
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
                    trial |= engine.pressure.is_trial();
                    let joined = engine.reason(e.id) == Some(crate::policy::Reason::AdmittedJoin);
                    let reason = if joined {
                        "admitted_join"
                    } else {
                        "admitted_new_group"
                    };
                    s.admitted = Some(reason);
                    emit(Admitted {
                        request_id,
                        prompt_tokens: s.prompt,
                        reason: reason.into(),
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
                    if let Some(new) = new_text(&full, &mut s.shown) {
                        let (text, done) = s.filter.push(new);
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
                        "canceled_shutdown" => "draining",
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
            intake.fail_pending();
            return Err(io::Error::other("backend stopped"));
        }
    }
}
