# Run the Python final tests against Rust

`tests/final.py` runs the twelve final tests of the Python repository (`python -m bench.final`) against this repository. Traces, prompts, options, limits and judges come from there. Only the engine and the service are replaced, so both projects answer the same questions.

Clone both repositories next to each other. Run everything from this one.

```sh
uv sync --project ../memory-aware --locked --extra mlx --extra llamacpp
uv run --project ../memory-aware --extra mlx --extra llamacpp python tests/final.py
uv run --project ../memory-aware --extra mlx --extra llamacpp python tests/final.py g4_decisions
```

The second line lists the tests, how long they take and what is missing. It starts nothing. The third starts one test. Results are in `bench-results/final/final-report.md`. A test that can pause continues when it is started again.

- Tests of speed and memory need a Mac with Apple silicon, external power and the model. Both services use one download: `uv run --project ../memory-aware engine pull coder-7b`.
- Results count only for a clean commit. The same rule applies to the Python repository, because its tests are part of the result.
- `g4_short_run` takes 2 hours and `g4_endurance` 8 hours, each in one piece. The second also needs `--long`.
- `--tiny` tries any test in minutes with a random model, also without a Mac. It proves nothing about speed or memory.

| Test | What runs for Rust |
|---|---|
| `g1_*`, `pressure` | `examples/bench_run.rs` replays the trace with the engine or its plain queue. MLX-LM is the unchanged control. |
| `correctness` | Greedy replies of the Rust engine, alone and in one group, compared with MLX-LM, and the Python tests of the MLX backend, called on Rust |
| `g4_decisions` | `examples/decide.rs` times the Rust scheduler on the states of the Python load |
| `memory`, `g2_service`, `g4_service`, `g4_short_run`, `g4_endurance` | The same service tests, started with the Rust executable |
| `g3_platforms` | The same checks: platform and model tests called on Rust, the demonstration, the pressure levels. `cargo test` is added. |

## The automatic suite

```sh
uv run --project ../memory-aware --extra mlx --extra llamacpp python tests/suite.py
```

This runs the Python tests unchanged on Rust, in a few minutes, without a model or a Mac. `examples/bridge.rs` lets them call the Rust scheduler, memory model, model backends and platform code. The service tests start the Rust program. On Linux:

| Of 2,086 Python tests | |
|---|---:|
| passed on Rust | 295 |
| failed | 0 |
| different: Rust does it in another way or has no such part | 101 |
| elsewhere: needs macOS, Windows, a GPU, a real model or Docker | 125 |
| Python only: tests a Python class and never calls Rust | 1,565 |

A test that passes without calling Rust counts as Python only, never as passed. `bench-results/suite/report.md` names each test that was not counted, with the reason. The Python-only tests build Python's own gateway, worker, settings and command line from parts, with stand-ins inside. They cannot be called on Rust. 52 service tests and `cargo test` cover the same areas in Rust, but less closely. Where a final test includes such tests, `cargo test` runs in their place.

## Where Rust still differs

- llama.cpp runs on the CPU only.
- `g1_*`: the simple queue is the one of Rust, as it shares the engine with the system under test. MLX-LM is the same program for both projects, so compare results across projects through it.
- `g2_service` and parts of `g3_platforms` and `correctness` run `cargo test` in place of Python tests of Python classes. Rust has far fewer of them.
- The warm-up prompt is another one. It runs before anything is measured.
- Error texts, exit codes of some commands and a few diagnostics differ. Status codes, error types and the named field were the same for 43 of 44 wrong and right API requests. Only `/v1/models/` is not redirected.

Two shorter checks need no model and no Mac:

```sh
uv run --project ../memory-aware python tests/compare_policy.py
uv run --project ../memory-aware python tests/compare_functionality.py ../memory-aware
```

The first gives both schedulers the same 5,000 random states and lists every different decision. The second runs 44 service tests on both services.
