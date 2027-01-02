//! The Rust half of tests/final.py. Reads one JSON job on stdin and prints one JSON result.
//! Python chooses the trace, prompts, limits and budget and judges the result. The engine,
//! policy, memory model and model adapter here are those of the service.
use memory_aware::{
    budgets,
    calibration::{measure_shapes, parse_table},
    engine::{Advance, Backend, Engine},
    llama::Runtime,
    policy::{Class, Config, Pressure, Recovery},
    protocol::Model,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    time::{Duration, Instant},
};

const READING_S: f64 = 0.25;

#[derive(Deserialize)]
#[serde(tag = "job", rename_all = "snake_case")]
enum Job {
    /// Context, block size and bytes per token of a model.
    Facts {
        model: Model,
        budget: u64,
    },
    /// Add the missing (positions, rows) to a calibration file.
    Calibrate {
        model: Model,
        budget: u64,
        chunk: u64,
        shapes: Vec<(u64, usize)>,
        file: PathBuf,
    },
    Replay(Box<Replay>),
    /// Greedy replies, each alone and then all in one group.
    Replies {
        model: Model,
        budget: u64,
        prompts: Vec<Vec<u32>>,
        reply: u64,
        chunk: u64,
    },
}
#[derive(Deserialize)]
struct Replay {
    model: Model,
    budget: u64,
    fifo: bool,
    config: Config,
    table: Value,
    requests: Vec<Request>,
    events: Vec<Action>,
}
#[derive(Deserialize)]
struct Request {
    class: Class,
    client: String,
    prompt: Vec<u32>,
    reply: u64,
    at_s: f64,
}
#[derive(Deserialize)]
struct Action {
    /// Index of the request to cancel. Without one, this changes the pressure.
    cancel: Option<usize>,
    pressure: Option<Pressure>,
    at_s: f64,
}
#[derive(Default, Serialize)]
struct Record {
    submitted_s: Option<f64>,
    admitted_s: Option<f64>,
    first_chunk_s: Option<f64>,
    first_text_s: Option<f64>,
    ended_s: Option<f64>,
    ending: Option<String>,
    output_tokens: usize,
}

/// Passes everything on and notes when it happened.
struct Tap {
    device: Runtime,
    started: Instant,
    records: Vec<Record>,
    /// Seconds, active, reusable and highest active bytes since the sample before.
    memory: Vec<(f64, u64, u64, u64)>,
    allocation_failures: usize,
    operations: u64,
}
impl Tap {
    fn now(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }
    fn note<T>(&mut self, result: Result<T, String>) -> Result<T, String> {
        self.operations += 1;
        if let Err(problem) = &result {
            eprintln!("{problem}");
            if memory_aware::engine::out_of_memory(problem) {
                self.allocation_failures += 1;
            }
        }
        let [active, _, reusable, peak] = self.device.measurements();
        self.memory.push((self.now(), active, reusable, peak));
        result
    }
    fn decode(&mut self, tokens: &[u32]) -> Result<String, String> {
        let text = self.device.decode(tokens);
        self.note(text)
    }
}
impl Backend for Tap {
    fn memory(&self) -> (u64, u64) {
        self.device.memory()
    }
    fn reusable(&self) -> u64 {
        self.device.reusable()
    }
    fn peak_seen(&self) -> u64 {
        self.device.peak_seen()
    }
    fn release_unused(&mut self) -> Result<(), String> {
        let done = self.device.release_unused();
        self.note(done)
    }
    fn is_alive(&self) -> bool {
        self.device.is_alive()
    }
    fn destroy(&mut self, g: u64, ids: &[u64]) -> Result<(), String> {
        let done = self.device.destroy(g, ids);
        self.note(done)
    }
    fn insert(&mut self, g: u64, id: u64, prompt: &[u32], reply: u64) -> Result<(), String> {
        let done = self.device.insert(g, id, prompt, reply);
        self.note(done)?;
        self.records[id as usize].admitted_s = Some(self.now());
        Ok(())
    }
    fn step(&mut self, g: u64, chunk: u64) -> Result<Vec<Advance>, String> {
        let done = self.device.step(g, chunk);
        let rows = self.note(done)?;
        let now = self.now();
        for row in &rows {
            let record = &mut self.records[row.id as usize];
            if row.consumed > 0 {
                record.first_chunk_s.get_or_insert(now);
            }
            record.output_tokens += row.tokens.len();
        }
        Ok(rows)
    }
    fn remove(&mut self, g: u64, id: u64) -> Result<(), String> {
        let done = self.device.remove(g, id);
        self.note(done)
    }
}

fn replay(job: Replay) -> Result<Value, String> {
    let mut device = Runtime::load(&job.model, job.budget)?;
    let mut cfg = job.config;
    budgets::warm_up(&mut device, cfg.chunk)?;
    let context = device.context();
    cfg.budget = job.budget;
    cfg.calibration = Some(parse_table(job.table.to_string().as_bytes())?);
    cfg.reserve_tokens = cfg.reserve_tokens.min(context);
    cfg.baseline = device.memory().0;
    cfg.bytes_per_token = device.bytes_per_token();
    cfg.block = device.block_tokens();
    cfg.cells = device.cells();
    let settings = json!({
        "baseline_bytes": cfg.baseline, "bytes_per_token": cfg.bytes_per_token,
        "block_tokens": cfg.block, "max_active": cfg.max_active, "max_groups": cfg.max_groups,
        "chunk_tokens": cfg.chunk, "queue_requests": cfg.max_waiting,
        "budget_bytes": cfg.budget,
    });
    let count = job.requests.len();
    let mut engine = Engine::new(
        Tap {
            device,
            started: Instant::now(),
            records: (0..count).map(|_| Record::default()).collect(),
            memory: vec![],
            allocation_failures: 0,
            operations: 0,
        },
        cfg,
    );
    engine.context = context;
    engine.fifo = job.fifo;

    // At the same time, requests come before events and keep the order of the trace.
    enum Item {
        Request(usize, Request),
        Action(Action),
    }
    let requests = job.requests.into_iter().enumerate();
    let mut items: Vec<_> = requests
        .map(|(i, r)| (r.at_s, Item::Request(i, r)))
        .chain(job.events.into_iter().map(|a| (a.at_s, Item::Action(a))))
        .collect();
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut items = items.into_iter().peekable();

    let mut replies = vec![Vec::<u32>::new(); count];
    let mut layout = vec![];
    let (mut native, mut recovery) = (Pressure::Normal, Recovery::default());
    let (mut trial, mut beat_at, mut ended) = (false, 0.0, 0);
    engine.backend_mut().started = Instant::now();
    engine.backend_mut().note(Ok(()))?;
    while ended < count || items.peek().is_some() {
        let now = engine.backend_mut().now();
        while items.peek().is_some_and(|(at, _)| *at <= now) {
            match items.next().unwrap().1 {
                Item::Request(i, r) => {
                    let at = engine.backend_mut().now();
                    engine.backend_mut().records[i].submitted_s = Some(at);
                    // A refusal arrives as an event like every other ending.
                    let ms = (at * 1000.) as u64;
                    let _ = engine.submit(i as u64, &r.client, r.class, r.prompt, r.reply, ms);
                }
                Item::Action(a) => {
                    if let Some(i) = a.cancel {
                        engine.cancel(i as u64);
                    }
                    if let Some(level) = a.pressure {
                        (native, beat_at) = (level, now);
                    }
                }
            }
        }
        let ms = (now * 1000.) as u64;
        let overrun = engine.pressure == Pressure::Normal && !engine.within_budget();
        if trial || overrun || engine.needs_reading() || now >= beat_at {
            beat_at = now + READING_S;
            let within = engine.within_budget();
            let failed = engine.take_allocation_failure();
            let level = if failed { Pressure::Critical } else { native };
            let previous = engine.pressure;
            engine.pressure = recovery.update(ms, Some(100), false, within, level, trial);
            engine.pressure_sample(ms, Some(100), false);
            if native == Pressure::Critical {
                engine.native_signal(ms);
            }
            trial = false;
            if matches!(
                engine.pressure.level(),
                Pressure::Constrained | Pressure::Critical
            ) {
                let reusable = engine.backend_mut().device.measurements()[2] > 0;
                engine.backend_mut().release_unused()?;
                let critical = Pressure::Critical;
                if reusable && engine.pressure == critical && previous != critical {
                    engine.relieved(ms);
                }
            }
        }
        let before = engine.backend_mut().operations;
        let events = engine.tick(ms);
        for event in &events {
            let i = event.id as usize;
            match event.kind.as_str() {
                "queued" | "chunk" => {}
                "admitted" => trial |= engine.pressure.is_trial(),
                "delta" => {
                    // Text is made at every step, as the service does.
                    replies[i].extend(&event.tokens);
                    let text = engine.backend_mut().decode(&replies[i])?;
                    let at = engine.backend_mut().now();
                    if !text.trim_end_matches('\u{fffd}').is_empty() {
                        engine.backend_mut().records[i]
                            .first_text_s
                            .get_or_insert(at);
                    }
                }
                ending => {
                    let at = engine.backend_mut().now();
                    let record = &mut engine.backend_mut().records[i];
                    if record.ending.is_none() {
                        (record.ended_s, record.ending) = (Some(at), Some(ending.into()));
                        ended += 1;
                    }
                }
            }
        }
        if events
            .iter()
            .any(|e| !matches!(e.kind.as_str(), "queued" | "chunk" | "delta"))
        {
            let (mut reserved, mut padded) = (0, 0);
            for group in engine.groups() {
                let charge = engine
                    .layout()
                    .price(group.rows.iter().map(|r| r.prompt + r.reply));
                reserved += charge.positions;
                padded += charge.wasted;
            }
            layout.push((engine.backend_mut().now(), reserved, padded));
        }
        if engine.is_idle() {
            let Some((at, _)) = items.peek() else {
                continue;
            };
            let left = at - engine.backend_mut().now();
            std::thread::sleep(Duration::from_secs_f64(left.max(0.)));
        } else if engine.backend_mut().operations == before {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let tap = engine.backend_mut();
    tap.release_unused()?;
    Ok(json!({
        "records": tap.records, "memory": tap.memory, "layout": layout,
        "allocation_failures": tap.allocation_failures, "settings": settings,
    }))
}

fn replies(
    device: &mut Runtime,
    prompts: &[Vec<u32>],
    ids: &[usize],
    group: u64,
    reply: u64,
    chunk: u64,
) -> Result<BTreeMap<usize, Vec<u32>>, String> {
    let mut written: BTreeMap<_, _> = ids.iter().map(|&i| (i, vec![])).collect();
    let (mut waiting, mut active) = (ids.iter(), 0);
    loop {
        // One more joins at every step.
        if let Some(&i) = waiting.next() {
            device.insert_sampled(group, i as u64, &prompts[i], reply, (0., 1.), true)?;
            active += 1;
        } else if active == 0 {
            device.release_unused()?;
            return Ok(written);
        }
        for row in device.step(group, chunk)? {
            written
                .get_mut(&(row.id as usize))
                .unwrap()
                .extend(row.tokens);
            if row.finish.is_some() {
                device.remove(group, row.id)?;
                active -= 1;
            }
        }
    }
}

fn run(job: Job) -> Result<Value, String> {
    match job {
        Job::Facts { model, budget } => {
            let device = Runtime::load(&model, budget)?;
            Ok(
                json!({"context": device.context(), "block": device.block_tokens(),
                "bytes_per_token": device.bytes_per_token()}),
            )
        }
        Job::Calibrate {
            model,
            budget,
            chunk,
            shapes,
            file,
        } => measure_shapes(&model, &shapes, chunk, budget, file).map(|()| Value::Null),
        Job::Replay(job) => replay(*job),
        Job::Replies {
            model,
            budget,
            prompts,
            reply,
            chunk,
        } => {
            let mut device = Runtime::load(&model, budget)?;
            let all: Vec<_> = (0..prompts.len()).collect();
            let mut alone = BTreeMap::new();
            for i in &all {
                alone.extend(replies(&mut device, &prompts, &[*i], 1, reply, chunk)?);
            }
            let together = replies(&mut device, &prompts, &all, 2, reply, chunk)?;
            Ok(json!({"alone": alone, "together": together}))
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "{}",
        run(serde_json::from_reader(std::io::stdin().lock())?)?
    );
    Ok(())
}
