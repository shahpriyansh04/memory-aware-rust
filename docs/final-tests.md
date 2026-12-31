# Run the Python final tests against Rust

`tests/final.py` runs the twelve final tests of the Python repository (`python -m bench.final`) against this repository. Traces, prompts, options, limits and judges come from there. Only the engine and the service are replaced, so both projects answer the same questions.

Clone both repositories next to each other. Run everything from this one.

```sh
uv sync --project ../memory-aware --locked --extra mlx
uv run --project ../memory-aware --extra mlx python tests/final.py
uv run --project ../memory-aware --extra mlx python tests/final.py g4_decisions
```

The second line lists the tests, how long they take and what is missing. It starts nothing. The third starts one test. Results are in `bench-results/final/final-report.md`. A test that can pause continues when it is started again.

- Tests of speed and memory need a Mac with Apple silicon, external power and the model. Both services use one download: `uv run --project ../memory-aware engine pull coder-7b`.
- Results count only for a clean commit. The same rule applies to the Python repository, because its tests are part of the result.
- `g4_short_run` takes 2 hours and `g4_endurance` 8 hours, each in one piece. The second also needs `--long`.
- `--tiny` tries any test in minutes with a random model, also without a Mac. It proves nothing about speed or memory.

| Test | What runs for Rust |
|---|---|
| `g1_*`, `pressure` | `examples/bench_run.rs` replays the trace with the engine or its plain queue. MLX-LM is the unchanged control. |
| `correctness` | Greedy replies of the Rust engine, alone and in one group, compared with MLX-LM |
| `g4_decisions` | `examples/decide.rs` times the Rust scheduler on the states of the Python load |
| `memory`, `g2_service`, `g4_service`, `g4_short_run`, `g4_endurance` | The same service tests, started with the Rust executable |
| `g3_platforms` | The demonstration against the Rust service, and `cargo test` |

Unit tests of Python modules cannot run on Rust code. Where a final test includes them, `cargo test` runs in their place.

Two shorter checks need no model and no Mac:

```sh
uv run --project ../memory-aware python tests/compare_policy.py
uv run --project ../memory-aware python tests/compare_functionality.py ../memory-aware
```

The first gives both schedulers the same 5,000 random states and lists every different decision. The second runs 44 service tests on both services.
