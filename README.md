# Memory-aware inference in Rust

Run short interactive requests alongside longer jobs while limiting the memory reserved for their key/value caches. The scheduler prices a new row both as a member of an existing group and as a separate group. It reserves capacity for interactive work and rotates service across three classes.

The scheduler, memory model, engine, replay runner, worker protocol and supervisor run in Rust. Real generation uses MLX-LM through an embedded Python binding in [mlx.rs](src/mlx.rs). This prototype targets local Qwen2-family checkpoints. The fake backend runs without a model or Python.

## Results so far

| Linux CPU measurement | Python median | Rust median | Interpretation |
|---|---:|---:|---|
| [Four concurrent requests](bench/paired/README.md) | 63.94 ms | 51.15 ms | 20% lower median elapsed time across six pairs. Rust was slower in one pair. |
| [512,000 cache prices](bench/results/pricing.md) | 1,340.38 ms | 8.82 ms | Identical checksum. The ratio includes different API and allocation costs. |
| [32 generated tokens](bench/results/decode.md) | 74.24 ms | 63.59 ms | 20 matching outputs in 10 pairs. Both use MLX-LM. |

Generation tests use a tiny untrained model. The four-request test includes queueing. The single-generation test isolates warm backend calls. Both exclude startup and the gateway. A production speedup remains unproven. The [reference benchmark](docs/adr/0010-g1-decision.md) needs an M4 MacBook Air with 16 GB of memory and the default 7B model.

## Build and run

Use current stable Rust and Cargo. From the checkout root run

```sh
cargo build --release --locked
cargo test --release --locked
target/release/memory-aware trace mixed 951 > /tmp/mixed.json
target/release/memory-aware replay /tmp/mixed.json
target/release/memory-aware replay /tmp/mixed.json --fifo
target/release/memory-aware bench overload 951
```

The five traces are `mixed`, `uniform`, `padding-heavy`, `three-class` and `overload`. Replay uses a simulated clock. Save the resolved JSON and give it to both implementations for matching arrivals. Their random generators differ.

## Test real generation on Linux CPU

Use Python 3.12 for the optional backend. On Apple silicon replace `mlx[cpu]` with `mlx`.

```sh
python3.12 -m venv .venv
export MLX_PYTHON="$PWD/.venv/bin/python"
"$MLX_PYTHON" -m pip install 'mlx[cpu]==0.33.0' mlx-lm==0.32.2 transformers==5.27.1
export MLX_MODEL="$PWD/tests/fixtures/tiny"
cargo test --locked --release -- --include-ignored
cargo run --release --example decode -- "$MLX_MODEL"
target/release/proof "$MLX_MODEL" smoke 1 > /tmp/smoke.jsonl
```

The included [fixture](tests/fixtures/README.md) exercises cache measurement, grouping, removing a row, token parity and a supervised worker. The proof runner compares the Rust scheduler, FIFO and upstream MLX-LM. The separate decode example measures the backend directly. Keep model directories local and trusted.

## Integration

- [Policy](src/policy.rs) accepts text-free snapshots and emits placements, reasons, pressure actions and the next group. [Memory](src/memory.rs) supports dense rectangles, cell counts, calibrated operation costs and two-phase release.
- [Engine](src/engine.rs) owns the backend, reservations and events. [Platform](src/platform.rs) reads macOS footprint, VM statistics and pressure independently of generation.
- [Gateway](src/gateway.rs) starts a [supervisor](src/supervisor.rs). Drive `next_event` continuously for crash detection, terminal failures and restart. [Recovery tests](tests/recovery.rs) show submission, control calls and drain. The worker command expects binary frames on stdin. Each frame has a four-byte big-endian length followed by protocol v1 JSON.
- Health and readiness probes are library functions. The HTTP chat service comes later. Live MLX generation uses the dense cache layout. Cell pricing is covered by the memory model. The active worker currently uses a single unified budget and a default temporary allowance. Calibrate the target device before relying on capacity estimates.

## Validation status

The first nine packages cover contracts, policy, accounting, MLX, trace replay, macOS sensors, the engine, the proof benchmark and worker recovery. This is a working implementation with open acceptance work. Full Python contract parity, model-scale pressure tests and the hardware gate remain open. CI runs release tests with the fake backend on Linux, macOS and Windows. Real MLX tests require the environment above.
