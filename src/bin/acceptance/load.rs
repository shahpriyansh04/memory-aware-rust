//! The timer encloses a real scheduling tick, including fake model advancement.
//! This is an upper bound on decision latency. No product defaults are changed.
use super::*;
use memory_aware::{
    engine::{Engine, Fake},
    memory::{Calibration, Kind, MIB, Shape},
    policy::{Class, Config, Pressure},
};
use rand::{Rng, SeedableRng, rngs::StdRng};

const ACTIVE: usize = 64;
const WAITING: usize = 1_000;

fn distribution(mut ns: Vec<u128>) -> Value {
    ns.sort_unstable();
    let at = |q: usize| ns[(q * ns.len()).div_ceil(100) - 1] as f64 / 1e6;
    json!({"count":ns.len(),"p50_ms":at(50),"p99_ms":at(99),"max_ms":at(100)})
}

fn machine(seed: usize, first: bool) -> Result<(Engine<Fake>, StdRng)> {
    let mut rng = StdRng::seed_from_u64(seed as u64);
    let mut table = Calibration::default();
    for kind in [
        Kind::Prefill,
        Kind::Join,
        Kind::Remove,
        Kind::Decode,
        Kind::Transition,
    ] {
        for (rows, positions) in [(8, 2048), (32, 8192), (72, 32768)] {
            table.0.push((
                Shape {
                    kind,
                    rows,
                    positions,
                    chunk: 256,
                },
                (64 + rows as u64) * MIB,
            ));
        }
    }
    let cfg = Config {
        max_active: ACTIVE + 8,
        max_groups: 12,
        max_waiting: WAITING + 80,
        max_per_client: 96,
        max_waiting_tokens: 32_768_000,
        budget: 24_576 * MIB,
        cells: (seed % 2 == 1).then_some(750_000),
        calibration: Some(table),
        ..Default::default()
    };
    let mut e = Engine::new(Fake::default(), cfg);
    for i in 0..ACTIVE + 8 {
        let (class, len) = match i % 3 {
            0 => (Class::Interactive, 512),
            1 => (Class::Normal, 2048),
            _ => (Class::Background, 8192),
        };
        e.submit(
            i as u64,
            "warm",
            class,
            vec![1; len],
            rng.gen_range(64..=512),
            0,
        )?;
    }
    e.tick(0);
    if e.groups().iter().map(|g| g.rows.len()).sum::<usize>() < ACTIVE {
        return Err("load setup could not admit 64 rows".into());
    }
    for i in 0..WAITING + 8 {
        enqueue(&mut e, &mut rng, 100 + i as u64, 1)?;
    }
    if first {
        e.pressure = [
            Pressure::Normal,
            Pressure::Constrained,
            Pressure::Critical,
            Pressure::Unknown,
        ][seed % 4];
    }
    Ok((e, rng))
}
fn enqueue(e: &mut Engine<Fake>, rng: &mut StdRng, id: u64, now: u64) -> Result<()> {
    let (class, typical) = match rng.gen_range(0..10) {
        0..=4 => (Class::Interactive, 512),
        5..=7 => (Class::Normal, 2000),
        _ => (Class::Background, 8000),
    };
    let count = rng.gen_range(64..=typical * 2);
    e.submit(
        id,
        &format!("client-{}", id % 40),
        class,
        vec![1; count],
        64 << rng.gen_range(0..6),
        now,
    )?;
    Ok(())
}

pub fn run(quick: bool) -> Result<Value> {
    let total = if quick { 300 } else { 6000 };
    let mut samples = Vec::new();
    let mut first = Vec::new();
    let mut status = Vec::new();
    let mut budget = Vec::new();
    let mut machine_no = 0;
    while samples.len() < total {
        let (mut e, mut rng) = machine(machine_no, false)?;
        machine_no += 1;
        let prior = samples.len();
        for step in 1..=300_u64 {
            if samples.len() == total
                || e.waiting().len() < WAITING
                || e.groups().iter().map(|g| g.rows.len()).sum::<usize>() < ACTIVE
            {
                break;
            }
            let t = Instant::now();
            let events = e.tick(step);
            samples.push(t.elapsed().as_nanos());
            if events
                .iter()
                .any(|a| a.kind.starts_with("failed") || a.kind.starts_with("reject"))
            {
                return Err("load tick rejected work".into());
            }
            if step % 10 == 1 {
                let t = Instant::now();
                std::hint::black_box(serde_json::to_vec(&(
                    e.groups(),
                    e.waiting(),
                    e.memory(),
                    e.reserved_positions(),
                ))?);
                status.push(t.elapsed().as_nanos());
                let t = Instant::now();
                std::hint::black_box(e.preview_budget(e.budget() * 99 / 100));
                budget.push(t.elapsed().as_nanos());
            }
            if rng.gen_bool(0.2) && !e.waiting().is_empty() {
                let i = rng.gen_range(0..e.waiting().len());
                e.cancel(e.waiting()[i].id);
                enqueue(&mut e, &mut rng, 2000 + step, step)?;
            }
        }
        if samples.len() == prior {
            return Err("insufficient queued work".into());
        }
    }
    for seed in 100_000..100_000 + if quick { 5 } else { 40 } {
        let (mut e, _) = machine(seed, true)?;
        let t = Instant::now();
        e.tick(1);
        first.push(t.elapsed().as_nanos());
    }
    let decisions = distribution(samples);
    Ok(
        json!({"active_min":ACTIVE,"waiting_min":WAITING,"engines":machine_no,
        "decision_time_passed":decisions["p99_ms"].as_f64().unwrap()<=5.,
        "limit_ms":5,"decisions":decisions,"first":distribution(first),
        "status_serialization":distribution(status),"budget":distribution(budget)}),
    )
}

#[test]
fn nearest_rank_and_load_shape() {
    let d = distribution((1..=100).map(|n| n * 1_000_000_u128).collect());
    assert_eq!(d["p99_ms"], 99.);
    for seed in [0, 1] {
        let (e, _) = machine(seed, false).unwrap();
        assert!(e.waiting().len() >= WAITING);
        assert!(e.groups().iter().map(|g| g.rows.len()).sum::<usize>() >= ACTIVE);
    }
}
