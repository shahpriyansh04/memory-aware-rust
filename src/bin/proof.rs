//! Paired fixed-arrival wall-clock runs. Redirect stdout to a JSONL file.
use memory_aware::{
    bench::{Request, generate},
    engine::{Backend, Engine, Event},
    mlx::MlxBackend,
    policy::{Class, Config},
};
use serde::Serialize;
use serde_json::json;
use std::{
    path::Path,
    time::{Duration, Instant},
};

#[derive(Serialize, Default)]
struct Timing {
    first_text_s: Option<f64>,
    completion_s: Option<f64>,
    status: String,
    output: Vec<u32>,
}

fn replay(
    path: &Path,
    trace: &str,
    target: &str,
    run: usize,
    requests: &[Request],
) -> Result<(), String> {
    let upstream = target == "mlx_lm";
    let mut cfg = Config::default();
    let mut device = if upstream {
        MlxBackend::control(path, cfg.budget)?
    } else {
        MlxBackend::load(path, cfg.budget)?
    };
    let inputs: std::collections::BTreeMap<String, Vec<u32>> = if trace == "paired" {
        serde_json::from_str(include_str!("../../bench/paired/prompts.json"))
            .map_err(|e| e.to_string())?
    } else {
        Default::default()
    };
    let mut prompts = vec![];
    for req in requests {
        if req.prompt_tokens as u64 + req.max_output_tokens > device.context() {
            return Err("trace exceeds model context".into());
        }
        if trace == "paired" {
            let tokens = inputs.get(&req.id).ok_or("missing paired prompt")?;
            if tokens.len() != req.prompt_tokens {
                return Err("paired prompt length mismatch".into());
            }
            prompts.push(tokens.clone());
            continue;
        }
        let base = device.render(&[(
            "user".into(),
            format!("Explain test {} for a Rust function.", req.prompt_seed),
        )])?;
        if base.is_empty() {
            return Err("empty template".into());
        }
        prompts.push(
            base.into_iter()
                .cycle()
                .take(req.prompt_tokens)
                .collect::<Vec<_>>(),
        );
    }
    device.insert(0, 0, &prompts[0][..prompts[0].len().min(64)], 4)?;
    while !device.step(0, 256)?.iter().any(|a| a.finish.is_some()) {}
    device.remove(0, 0)?;
    device.release_unused()?;
    device.reset_peak();
    cfg.baseline = device.memory().0;
    cfg.bytes_per_token = device.bytes_per_token();
    cfg.block = device.block_tokens();
    let context = device.context();
    let geometry = json!({"baseline_bytes":cfg.baseline,"bytes_per_token":cfg.bytes_per_token,"block_tokens":cfg.block,"context":context});
    let mut engine = Engine::new(device, cfg);
    engine.context = context;
    engine.fifo = target == "fifo";
    let mut times: Vec<Timing> = requests.iter().map(|_| Timing::default()).collect();
    let (mut pending, mut done) = (0, 0);
    let started = Instant::now();
    while done < requests.len() {
        let now = started.elapsed().as_secs_f64();
        if now > 3600.0 {
            return Err("run timed out".into());
        }
        while pending < requests.len() && requests[pending].at_s <= now {
            let r = &requests[pending];
            let id = pending as u64;
            if upstream {
                engine
                    .backend_mut()
                    .insert(0, id, &prompts[pending], r.max_output_tokens)?;
            } else {
                // Engine reports rejected submissions via the same event stream.
                let _ = engine.submit(
                    id,
                    &r.client,
                    r.service_class,
                    std::mem::take(&mut prompts[pending]),
                    r.max_output_tokens,
                    (r.at_s * 1000.) as u64,
                );
            }
            pending += 1;
        }
        if pending == done {
            std::thread::sleep(Duration::from_secs_f64(
                (requests[pending].at_s - now).max(0.),
            ));
            continue;
        }
        let mut events = vec![];
        if upstream {
            for a in engine.backend_mut().step(0, 256)? {
                if !a.tokens.is_empty() {
                    events.push(Event {
                        id: a.id,
                        kind: "delta".into(),
                        tokens: a.tokens,
                    });
                }
                if let Some(kind) = a.finish {
                    engine.backend_mut().remove(0, a.id)?;
                    events.push(Event {
                        id: a.id,
                        kind,
                        tokens: vec![],
                    });
                }
            }
        } else {
            events = engine.tick((now * 1000.) as u64);
        }
        for e in events {
            let i = e.id as usize;
            let t = &mut times[i];
            let elapsed = || started.elapsed().as_secs_f64() - requests[i].at_s;
            match e.kind.as_str() {
                "delta" => {
                    t.output.extend(e.tokens);
                    // For paired engine measurements, include decoding on every
                    // step, matching the original engine's streaming workload.
                    if (trace == "paired" || t.first_text_s.is_none())
                        && !engine
                            .backend_mut()
                            .decode(&t.output)?
                            .trim_end_matches('�')
                            .is_empty()
                    {
                        t.first_text_s.get_or_insert_with(elapsed);
                    }
                }
                "admitted" | "queued" | "chunk" => {}
                _ => {
                    if !t.status.is_empty() {
                        return Err("duplicate terminal event".into());
                    }
                    t.status = e.kind;
                    t.completion_s = Some(elapsed());
                    done += 1;
                }
            }
        }
    }
    let duration = started.elapsed().as_secs_f64();
    let complete = times
        .iter()
        .zip(requests)
        .all(|(t, r)| t.status == "length" && t.output.len() as u64 == r.max_output_tokens);
    let mut ttft = vec![];
    let mut background = None;
    for (t, r) in times.iter().zip(requests) {
        if r.service_class == Class::Interactive {
            ttft.push(t.first_text_s)
        }
        if r.service_class == Class::Background {
            background = t.completion_s
        }
    }
    let p95 = if complete && !ttft.is_empty() && ttft.iter().all(Option::is_some) {
        ttft.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ttft[(ttft.len() * 95).div_ceil(100) - 1]
    } else {
        None
    };
    let throughput =
        complete.then(|| times.iter().map(|t| t.output.len()).sum::<usize>() as f64 / duration);
    println!(
        "{}",
        json!({"geometry":geometry,"trace":trace,"target":target,"run":run,"model":path.file_name().and_then(|x|x.to_str()),"os":std::env::consts::OS,"arch":std::env::consts::ARCH,"seed":951,"requests":requests,"results":times,"complete":complete,"elapsed_s":duration,"peak_bytes":engine.backend_mut().peak(),"interactive_p95_s":p95,"review_s":background.filter(|_|complete),"tokens_s":throughput})
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or(
        "usage: proof MODEL_DIR [all|paired|smoke|uniform|mixed|padding-heavy] [RUNS] [--start N]",
    )?;
    let mode = args.next().unwrap_or("all".into());
    let runs = args
        .next()
        .unwrap_or("5".into())
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    if runs == 0 {
        return Err("runs must be positive".into());
    }
    let first = match args.next().as_deref() {
        Some("--start") => args
            .next()
            .ok_or("missing start index")?
            .parse::<usize>()
            .map_err(|e| e.to_string())?,
        None => 0,
        _ => return Err("expected --start N".into()),
    };
    let end = first.checked_add(runs).ok_or("run index overflow")?;
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    if mode == "paired" {
        let t: memory_aware::bench::Trace =
            serde_json::from_str(include_str!("../../bench/paired/trace.json"))
                .map_err(|e| e.to_string())?;
        for run in first..end {
            replay(Path::new(&path), "paired", "engine", run, &t.requests)?;
        }
        return Ok(());
    }
    let traces = match mode.as_str() {
        "all" => vec!["mixed", "uniform", "padding-heavy"],
        "mixed" | "uniform" | "padding-heavy" | "smoke" => vec![mode.as_str()],
        _ => return Err("unknown trace".into()),
    };
    for name in traces {
        let mut jobs = generate(if name == "smoke" { "mixed" } else { name }, 951)?.requests;
        if name == "smoke" {
            jobs.truncate(4);
            for (i, r) in jobs.iter_mut().enumerate() {
                r.prompt_tokens = if i == 0 { 128 } else { 32 };
                r.max_output_tokens = 8;
                r.at_s = i as f64 / 1000.;
            }
        }
        jobs.sort_by(|a, b| a.at_s.total_cmp(&b.at_s));
        for run in first..end {
            let mut targets = ["engine", "fifo", "mlx_lm"];
            targets.rotate_left(run % 3);
            for target in targets {
                replay(Path::new(&path), name, target, run, &jobs)?;
            }
        }
    }
    Ok(())
}
