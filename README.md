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
- The [local service](src/app.rs) exposes health and readiness, OpenAI-compatible chat, request inspection and the operator page. The live worker uses a unified budget and dense cache layout.

## Try the local service

On Linux or macOS, create one key per client. Keep the printed values private. The operator key is shown once and can be rotated with `key reset-admin`.

```sh
export PATH="$PWD/target/release:$PATH"
memory-aware key show-admin
memory-aware key create editor --class interactive
memory-aware serve fake --port 9000
```

Open http://127.0.0.1:9000/ and connect with the operator key. Use the editor key as the bearer token for an OpenAI client with base URL `http://127.0.0.1:9000/v1` and model `fake`. The simulated model returns deterministic text. Stop with Ctrl+C.

To use the optional MLX backend, install its dependencies as described above. The following example downloads roughly 880 MB. Run calibration on the intended device. Repeat it for other row counts and lengths to extend the measured table.

```sh
memory-aware doctor
memory-aware catalog
memory-aware pull coder-1.5b --backend mlx
memory-aware list
memory-aware calibrate coder-1.5b --positions 2048 --rows 4
memory-aware serve coder-1.5b --port 9000 --budget auto
```

Pass `--config FILE` for TOML settings. Command-line settings override `ENGINE_SETTING_*` environment variables, which override the file. A numeric budget is in MiB. Models, keys, calibration and default settings live under `$XDG_DATA_HOME/memory-aware` (Linux default `~/.local/share/memory-aware`) or `~/Library/Application Support/memory-aware` on macOS. The Rust service uses its own data directory.

See the [implementation comparison](docs/parity.md) for verification scope, backend dependencies and open hardware gates.
