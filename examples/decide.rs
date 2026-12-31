//! Answers one saved scheduling state per input line with the decision for it, and how many
//! nanoseconds the decision, a status report and a budget check took.
//! tests/rust_engine.py asks the Python policy the same questions.
use memory_aware::policy::{Snapshot, preview};
use std::{
    hint::black_box,
    io::{BufRead, Write},
    time::Instant,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let state = Snapshot::from_json(&line?)?;
        let mut ns = vec![];
        let start = Instant::now();
        let plan = black_box(state.replay());
        ns.push(start.elapsed().as_nanos() as u64);
        let start = Instant::now();
        black_box(serde_json::to_vec(&(&state.groups, &state.waiting))?);
        ns.push(start.elapsed().as_nanos() as u64);
        let start = Instant::now();
        let lower = state.config.budget / 100 * 99;
        black_box(preview(
            &state.config,
            &state.groups,
            state.used,
            state.live,
            lower,
        ));
        ns.push(start.elapsed().as_nanos() as u64);
        writeln!(out, "{}", serde_json::to_string(&(plan, ns))?)?;
    }
    Ok(())
}
