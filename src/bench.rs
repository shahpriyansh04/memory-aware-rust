//! Fixed-arrival replay. Simulated milliseconds never represent measured device time.
use crate::{
    engine::{Engine, Fake},
    policy::{Class, Config, Pressure},
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Deserialize, Serialize)]
pub struct Request {
    pub id: String,
    pub service_class: Class,
    pub prompt_tokens: usize,
    pub max_output_tokens: u64,
    pub client: String,
    pub at_s: f64,
    pub prompt_seed: u32,
}
#[derive(Deserialize, Serialize)]
pub struct Action {
    pub kind: String,
    pub request: Option<String>,
    pub level: Option<String>,
    pub at_s: f64,
}
#[derive(Deserialize, Serialize)]
pub struct Trace {
    pub format_version: u8,
    #[serde(default)]
    pub description: String,
    pub name: String,
    pub seed: u64,
    pub requests: Vec<Request>,
    #[serde(default)]
    pub events: Vec<Action>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct Outcome {
    pub id: String,
    pub arrival_ms: u64,
    pub first_token_ms: Option<u64>,
    pub end_ms: u64,
    pub tokens: u64,
    pub status: String,
}
#[derive(Debug, Serialize, PartialEq)]
pub struct Report {
    pub simulated: bool,
    pub name: String,
    pub seed: u64,
    pub fifo: bool,
    pub elapsed_ms: u64,
    pub completed: usize,
    pub failed: usize,
    pub interactive_p95_ms: Option<u64>,
    pub results: Vec<Outcome>,
}

pub fn generate(name: &str, seed: u64) -> Result<Trace, String> {
    use Class::*;
    let mut state = seed;
    let mut draw = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) as u32
    };
    let mut requests = vec![];
    let mut events = vec![];
    let mut add = |id: String,
                   service_class,
                   prompt_tokens,
                   max_output_tokens,
                   client: String,
                   at_s,
                   prompt_seed| {
        requests.push(Request {
            id,
            service_class,
            prompt_tokens,
            max_output_tokens,
            client,
            at_s,
            prompt_seed,
        })
    };
    if matches!(name, "mixed" | "three-class" | "overload") {
        add(
            "review".into(),
            Background,
            8192,
            256,
            "reviewer".into(),
            0.,
            draw(),
        )
    }
    match name {
        "mixed" | "three-class" => {
            if name == "three-class" {
                for i in 0..4 {
                    add(
                        format!("chat-{i}"),
                        Normal,
                        2048,
                        256,
                        format!("chat-{i}"),
                        4. * draw() as f64 / 4294967296.,
                        draw(),
                    )
                }
            }
            let mut time = 0.001;
            for i in 0..if name == "mixed" { 100 } else { 20 } {
                add(
                    format!("question-{i:03}"),
                    Interactive,
                    512,
                    64,
                    format!("user-{:02}", i % 20),
                    time,
                    draw(),
                );
                let gap = if name == "mixed" { 6.0 } else { 1.0 };
                time -= gap * (1. - draw() as f64 / 4294967296.).ln();
            }
        }
        "padding-heavy" => {
            add(
                "long".into(),
                Normal,
                8192,
                256,
                "client".into(),
                0.,
                draw(),
            );
            for i in 0..3 {
                add(
                    format!("short-{i}"),
                    Normal,
                    512,
                    256,
                    "client".into(),
                    0.,
                    draw(),
                )
            }
        }
        "uniform" => {
            for i in 0..32 {
                add(
                    format!("job-{i:02}"),
                    Normal,
                    512,
                    64,
                    format!("group-{}", i / 4),
                    0.,
                    draw(),
                )
            }
        }
        "overload" => {
            add(
                "impossible".into(),
                Normal,
                40000,
                256,
                "client".into(),
                0.,
                draw(),
            );
            for i in 0..60 {
                add(
                    format!("job-{i:02}"),
                    [Background, Normal, Interactive][(draw() % 3) as usize],
                    512 << (draw() % 4),
                    128,
                    format!("client-{}", i % 10),
                    8. * draw() as f64 / 4294967296.,
                    draw(),
                )
            }
            for i in 0..40 {
                add(
                    format!("burst-{i:02}"),
                    Normal,
                    512,
                    128,
                    format!("burst-{}", i % 8),
                    1.,
                    draw(),
                )
            }
            for (request, at_s) in [("review", 0.051), ("burst-20", 1.01)] {
                events.push(Action {
                    kind: "cancel".into(),
                    request: Some(request.into()),
                    level: None,
                    at_s,
                })
            }
            for (i, l) in ["constrained", "normal", "critical", "constrained", "normal"]
                .iter()
                .enumerate()
            {
                events.push(Action {
                    kind: "pressure".into(),
                    request: None,
                    level: Some(l.to_string()),
                    at_s: (3 + i) as f64,
                })
            }
        }
        _ => return Err("unknown trace".into()),
    }
    Ok(Trace {
        format_version: 1,
        description: format!("Fixed-arrival {name} workload"),
        name: name.into(),
        seed,
        requests,
        events,
    })
}

pub fn trace_json(name: &str, seed: u64) -> Result<String, String> {
    serde_json::to_string(&generate(name, seed)?).map_err(|e| e.to_string())
}
pub fn run(name: &str, seed: u64, fifo: bool) -> Result<Report, String> {
    simulate(generate(name, seed)?, fifo)
}
pub fn replay(json: &str, fifo: bool) -> Result<Report, String> {
    simulate(serde_json::from_str(json).map_err(|e| e.to_string())?, fifo)
}

fn millis(at: f64) -> u64 {
    (at * 1000.).round() as u64
}
fn simulate(mut t: Trace, fifo: bool) -> Result<Report, String> {
    if t.format_version != 1 || t.requests.is_empty() {
        return Err("expected nonempty resolved v1 trace".into());
    }
    t.requests.sort_by(|a, b| a.at_s.total_cmp(&b.at_s));
    t.events.sort_by(|a, b| a.at_s.total_cmp(&b.at_s));
    let mut ids = HashMap::new();
    let mut results = vec![];
    for (i, r) in t.requests.iter().enumerate() {
        if !(0.0..=86400.).contains(&r.at_s)
            || r.prompt_tokens == 0
            || r.max_output_tokens == 0
            || ids.insert(&r.id, i as u64).is_some()
        {
            return Err("invalid request or duplicate ID".into());
        }
        results.push(Outcome {
            id: r.id.clone(),
            arrival_ms: millis(r.at_s),
            first_token_ms: None,
            end_ms: 0,
            tokens: 0,
            status: String::new(),
        });
    }
    if t.events.iter().any(|a| !(0.0..=86400.).contains(&a.at_s)) {
        return Err("invalid event time".into());
    }
    let mut e = Engine::new(Fake::default(), Config::default());
    e.fifo = fifo;
    let (mut now, mut i, mut j, mut ticks) = (0, 0, 0, 0);
    while i < t.requests.len() || j < t.events.len() || !e.is_idle() {
        ticks += 1;
        if ticks > 2_000_000 {
            return Err("replay exceeded step limit".into());
        }
        if e.is_idle() {
            now = now.max(
                results
                    .get(i)
                    .map_or(u64::MAX, |r| r.arrival_ms)
                    .min(t.events.get(j).map_or(u64::MAX, |a| millis(a.at_s))),
            );
        }
        while i < t.requests.len() && results[i].arrival_ms <= now {
            let r = &t.requests[i];
            let _ = e.submit(
                i as u64,
                &r.client,
                r.service_class,
                vec![r.prompt_seed; r.prompt_tokens.min(32769)],
                r.max_output_tokens,
                results[i].arrival_ms,
            );
            i += 1;
        }
        while j < t.events.len() && millis(t.events[j].at_s) <= now {
            let a = &t.events[j];
            match a.kind.as_str() {
                "cancel" => e.cancel(
                    *ids.get(a.request.as_ref().ok_or("missing ID")?)
                        .ok_or("unknown ID")?,
                ),
                "pressure" => {
                    e.pressure = match a.level.as_deref() {
                        Some("normal") => Pressure::Normal,
                        Some("constrained") => Pressure::Constrained,
                        Some("critical") => Pressure::Critical,
                        Some("unknown") => Pressure::Unknown,
                        _ => return Err("invalid pressure".into()),
                    }
                }
                _ => return Err("invalid event".into()),
            }
            j += 1;
        }
        let events = e.tick(now);
        now += 1;
        for a in events {
            let r = &mut results[a.id as usize];
            match a.kind.as_str() {
                "queued" | "admitted" | "chunk" => (),
                "delta" => {
                    r.first_token_ms.get_or_insert(now);
                    r.tokens += a.tokens.len() as u64;
                }
                _ => {
                    r.status = a.kind;
                    r.end_ms = now;
                }
            }
        }
    }
    let mut latencies = vec![];
    let mut completed = 0;
    for (r, q) in results.iter().zip(&t.requests) {
        if r.status == "length" && r.tokens == q.max_output_tokens {
            completed += 1;
            if q.service_class == Class::Interactive {
                latencies.push(r.first_token_ms.ok_or("missing token")? - r.arrival_ms)
            }
        }
    }
    latencies.sort_unstable();
    let interactive_p95_ms = latencies
        .get((latencies.len() * 95).div_ceil(100).saturating_sub(1))
        .copied();
    Ok(Report {
        simulated: true,
        name: t.name,
        seed: t.seed,
        fifo,
        elapsed_ms: now,
        completed,
        failed: results.len() - completed,
        interactive_p95_ms,
        results,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deterministic() {
        for name in [
            "mixed",
            "three-class",
            "padding-heavy",
            "uniform",
            "overload",
        ] {
            for fifo in [true, false] {
                let r = run(name, 42, fifo).unwrap();
                assert_eq!(r, replay(&trace_json(name, 42).unwrap(), fifo).unwrap());
                assert_eq!(r.failed > 0, name == "overload");
                assert!(r.results.iter().all(|x| !x.status.is_empty()));
            }
        }
    }
}
