# Scheduling and generation on Linux CPU

This workload starts one background request (128 prompt tokens) followed by three interactive requests (32 each) at 1 ms intervals. Each generates eight tokens. The [trace](trace.json) and [prompt IDs](prompts.json) were fixed before timing. The original engine emitted the same prompt digest in every measured run. The Rust runner reads the exact IDs and checks the lengths.

## Results

| Median of six runs | [Python](stream-py.jsonl) | [Rust + MLX-LM](stream-rs.jsonl) |
|---|---:|---:|
| Elapsed | 63.94 ms | 51.15 ms |
| Interactive p95 first text | 23.67 ms | 19.59 ms |
| Tokens per second | 501.37 | 629.42 |
| Peak active bytes | 1,000,241 | 1,008,426 |

All 48 requests finished at the requested length. Rust finished sooner in five pairs and took 98.00 ms in the sixth versus Python’s 66.64 ms. The median elapsed time was 20% lower. Measured peak allocation was slightly higher. The Python recorder stores output counts, so token identity is verified separately by the [direct backend comparison](../results/decode.md).

## Method

Run six pairs, alternating which implementation starts first. Each process uses CPU 2 on a shared AMD EPYC 9V74 VM, 8 GiB budget, the same [untrained local checkpoint](../../tests/fixtures/tiny), and a four-token warmup. Use CPython 3.12.14, MLX 0.33.0 CPU, MLX-LM 0.32.2 and Rust 1.100.1 release. Exclude imports, loading, prompt creation and warmup. Include scheduling, prefilling, generation and decoding. Neither runner includes a network or gateway.

Elapsed time runs from trace start to the final completion. For Rust, add scheduled arrival to each relative completion before taking the maximum. Throughput divides 32 tokens by that elapsed time. Interactive p95 uses nearest rank, which here means the slowest of just three interactive requests. Report medians across runs. Peak bytes refer to MLX allocator readings, excluding process memory and IPC. Sampling points differ across implementations.

Both engines call MLX-LM. Python uses the original benchmark recorder, calibration table and incremental detokenizer. Rust uses a conservative temporary memory allowance and decodes the accumulated output over IPC each step. These are implementation comparisons. The measurements do not isolate language runtime cost. In particular the very short prompts leave little opportunity for memory pressure.

## Repeat

With the MLX environment in the [project README](../../README.md), run the Rust half once per pair.

```sh
taskset -c 2 target/release/proof tests/fixtures/tiny paired 1
```

For the original baseline use the Python checkout at revision 0ec764c7 with its dependencies and MLX installed. Set TRACE and MODEL to the absolute paths of this trace and fixture. Run the following from the original checkout in a fresh process for each sample. The first calibration is cached outside the checkout. Keep the cache specific to the model and machine.

```sh
taskset -c 2 python -B - <<'PY'
from bench.runner import calibrate_here, run_here
from bench.targets import Spec
from bench.trace import load
from dataclasses import asdict, replace
from pathlib import Path
import json, os
t = load(Path(os.environ["TRACE"]))
s = Spec("engine", "mlx", Path(os.environ["MODEL"]), "tiny", budget_bytes=8<<30)
s = replace(s, calibration=calibrate_here(s,t,Path("/tmp/paired-tiny-calibration.json")))
r = run_here(s,t,0)
assert not r.error and all(x.outcome=="finished" and x.output_tokens==8 for x in r.requests)
print(json.dumps(dict(digest=r.prompt_digest,results=[asdict(x) for x in r.requests],
    peak_bytes=max(max(x.peak.values(),default=0) for x in r.memory))))
PY
```

The [pilot Python](pilot-py.jsonl) and [pilot Rust](pilot-rs.jsonl) runs used a Rust timing loop that stopped decoding after first text. The final comparison includes decoding throughout generation. The pilot is kept separately and excluded from the final table.
