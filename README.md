# Memory-aware inference in Rust

Run short interactive requests alongside longer jobs while limiting the memory reserved for their key/value caches. The scheduler prices a new row both as a member of an existing group and as a separate group. It reserves capacity for interactive work and rotates service across three classes.

`Rust` `Tokio` `Axum` `Tower` `Serde` `Python` `MLX-LM` `llama.cpp` `GGUF` `KV cache` `OpenAI-style API`

The scheduler, memory model, engine, replay runner, worker protocol and supervisor run in Rust. Real generation uses [MLX-LM](src/mlx.rs) or the [llama.cpp CPU adapter](src/llama.rs). Both adapters require a Python runtime. The fake backend runs without a model or Python.

## Results so far

| Linux CPU measurement | Python median | Rust median | Interpretation |
|---|---:|---:|---|
| [Four concurrent requests](bench/paired/README.md) | 63.94 ms | 51.15 ms | 20% lower median elapsed time across six pairs. Rust was slower in one pair. |
| [512,000 cache prices](bench/results/pricing.md) | 1,340.38 ms | 8.82 ms | Identical checksum. The ratio includes different API and allocation costs. |
| [32 generated tokens](bench/results/decode.md) | 74.24 ms | 63.59 ms | 20 matching outputs in 10 pairs. Both use MLX-LM. |

Generation tests use a tiny untrained model. The four-request test includes queueing. The single-generation test isolates warm backend calls. Both exclude startup and the gateway. A production speedup remains unproven. The [reference benchmark](docs/adr/0010-g1-decision.md) needs an M4 MacBook Air with 16 GB of memory and the default 7B model.

## Tech stack and why

```mermaid
flowchart LR
  C[Client] --> H[HTTP server: axum]
  H --> S[Scheduler and memory model]
  S --> V[Supervisor]
  V -->|messages| W[Worker process]
  W --> M[MLX-LM or llama.cpp]
```

| Technology | What it does here | Why it fits |
|---|---|---|
| **Rust** | Scheduler, memory model, server, supervisor | The scheduler prices many possible groups before it admits a row. Rust makes that cheap, and has no garbage collector to pause it or blur memory measurements |
| **tokio, axum** | HTTP server, streaming and cancellation | Many clients wait on one model. Async tasks hold each open stream without a thread of its own |
| **Separate worker process** | Runs the model | A crash or memory failure in the model library ends the worker, not the server, which can then restart it |
| **MLX-LM** | Generation on Apple silicon | Built for memory shared by CPU and GPU, which is the case this project targets |
| **llama.cpp** | Generation from GGUF files | Covers machines without Apple silicon and a common model format |
| **Python, only in the adapters** | Calls the two model libraries | Reuses tested model code. Everything that decides what runs next stays in Rust and works without Python |
| **OpenAI-style endpoints** | Public API | Existing clients can connect by changing the address |
| **Simulated clock and fake backend** | Replay and tests | Scheduling decisions can be repeated without a model, and compared with first-in-first-out on the same arrivals |

### Decisions worth explaining

- **Reserve before running.** A row is admitted only if the peak size of its cache fits the budget. Admitting first and hoping can run out of memory halfway through a reply.
- **Group only when it pays.** Rows in a group share work, but short rows are padded to match long ones. Each new row is priced both ways.
- **Keep room for interactive requests.** Otherwise a few long jobs could fill the memory and block every short question.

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
cargo test --locked --release -- --include-ignored --skip llama::tests::local_gguf
cargo run --release --example decode -- "$MLX_MODEL"
target/release/proof "$MLX_MODEL" smoke 1 > /tmp/smoke.jsonl
```

The included [fixture](tests/fixtures/README.md) exercises cache measurement, grouping, removing a row, token parity and a supervised worker. The proof runner compares the Rust scheduler, FIFO and upstream MLX-LM. The separate decode example measures the backend directly. Keep model directories local and trusted.

## Integration

- [Policy](src/policy.rs) accepts text-free snapshots and emits placements, reasons, pressure actions and the next group. [Memory](src/memory.rs) supports dense rectangles, cell counts, calibrated operation costs and two-phase release.
- [Engine](src/engine.rs) owns the backend, reservations and events. [Platform](src/platform.rs) reads macOS footprint, VM statistics and pressure independently of generation.
- [Gateway](src/gateway.rs) starts a [supervisor](src/supervisor.rs). Drive `next_event` continuously for crash detection, terminal failures and restart. [Recovery tests](tests/recovery.rs) show submission, control calls and drain. The worker command expects binary frames on stdin. Each frame has a four-byte big-endian length followed by protocol v1 JSON.
- The [local service](src/app.rs) exposes health and readiness, OpenAI-compatible chat, request inspection and the operator page. MLX uses a dense cache. The GGUF adapter accounts for fixed cache cells separately.

## Try the local service

On Linux or macOS, create one key per client. Keep the printed values private. The operator key is shown once and can be rotated with `key reset-admin`.

```sh
export PATH="$PWD/target/release:$PATH"
memory-aware key show-admin
memory-aware key create editor --class interactive
memory-aware serve fake --port 9000
```

Open http://127.0.0.1:9000/ and connect with the operator key. Use the editor key as the bearer token for an OpenAI client with base URL `http://127.0.0.1:9000/v1` and model `fake`. The simulated model returns deterministic text. Stop with Ctrl+C.

To use the optional MLX backend, install its dependencies as described above. The following example downloads roughly 880 MB. Run calibration on the intended device. It measures every size the limits allow, and continues after an interruption. `--fresh` starts again. `--positions` and `--rows` measure one size only.

```sh
memory-aware doctor
memory-aware catalog
memory-aware pull coder-1.5b --backend mlx
memory-aware list
memory-aware calibrate coder-1.5b --backend mlx
memory-aware serve coder-1.5b --backend mlx --port 9000 --budget auto
```

Pass `--config FILE` for TOML settings. Command-line settings override `ENGINE_SETTING_*` environment variables, which override the file. A numeric budget is in MiB. Models, keys, calibration and default settings live under `$XDG_DATA_HOME/memory-aware` (Linux default `~/.local/share/memory-aware`) `~/Library/Application Support/memory-aware` on macOS, or `%LOCALAPPDATA%\memory-aware` on Windows. The Rust service uses its own data directory.

See the [implementation comparison](docs/parity.md) for verification scope, backend dependencies and open hardware gates.

## GGUF on CPU

The default backend is MLX on macOS and llama.cpp on Linux and Windows. Use the same backend when downloading, calibrating and serving a model. The GGUF adapter uses the CPU and requires a compatible installation of `llama-cpp-python==0.3.38`. Set `LLAMA_PYTHON` to the absolute path of the interpreter that can import it.

```sh
memory-aware pull coder-1.5b --backend llamacpp
memory-aware calibrate coder-1.5b --backend llamacpp
memory-aware serve coder-1.5b --backend llamacpp
```

To run the local GGUF integration test, set `LLAMA_MODEL` to a trusted small GGUF file and run `cargo test --release --locked --lib llama::tests::local_gguf -- --ignored`.

## Serve multiple models

For an example that requires no download, save this as `two.toml` and run `memory-aware serve --config two.toml`.

```toml
budget = 8000
[[models]]
alias = "fake"
weight = 3
[[models]]
alias = "fake-again"
weight = 1
```

The service starts one supervised process per alias. Each receives its minimum memory first. The weights divide the remaining memory. A model on the command line overrides the list. Replace the simulated names with downloaded and calibrated aliases for real use.

On the operator page, inspect each worker, change the class of a waiting request, pause or resume a group, or preview and apply a unified memory budget. The server checks the group version or settings generation before applying a change. Budget changes survive worker restarts. Restarting the entire service reloads the settings file. Operator credentials are required for `/metrics` and `/api/diagnostics`.

## Run the same final tests as the Python project

`tests/final.py` runs the Python project's final tests against this engine. Without a test name it lists them. See the [guide](docs/final-tests.md).

```sh
uv run --project ../memory-aware --extra mlx --extra llamacpp python tests/final.py
```

## Packaging and acceptance

Follow the [package and acceptance guide](docs/acceptance.md) to build a local archive, verify an isolated install and removal, or run the release checks. A short local run uses a simulated model and records its limitations in the report.

```sh
cargo build --release --locked --bins
target/release/acceptance --quick --seconds 5 --out target/checks
```

### Compare service functionality one test at a time

Use a trusted local checkout of the reference project with its development
environment and CLI installed. Run from the Rust repository on Linux, adjusting
the path to that checkout.

```sh
cargo build --release --locked --bin memory-aware
REF=../memory-aware
"$REF/.venv/bin/python" -B tests/compare_functionality.py "$REF"
```

The runner executes the reference end-to-end suite and the live metrics case
first against Python and then against Rust. Both runs use the same simulated
hardware, fixtures and assertions in separate processes. The Rust run swaps
the command and worker name. Tests of the harness itself and in-process
Python internals are excluded. The final table pairs results by test ID.
Missing, skipped or unsuccessful cases and empty runs return a nonzero exit
code. Use `--binary PATH` for a custom Rust build. Test durations include
service startup and simulated delays and should not be used for throughput
comparisons.
