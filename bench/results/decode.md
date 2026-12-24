# Warm MLX backend on Linux CPU

Median time to produce 32 tokens was **74.24 ms for Python and 63.59 ms for the Rust adapter** (1.17× ratio of medians). The distributions overlap and both contain outliers. This small test on a shared VM does not establish a reliable speed advantage. Both use MLX-LM. The Rust adapter runs it in a Python subprocess and includes IPC in the timing.

All 20 measured outputs matched token for token.

```text
[207,37,88,75,92,75,139,75,139,75,139,75,139,75,139,75,139,75,139,72,30,70,70,30,131,180,100,234,52,139,75,139]
```

## Protocol

- AMD EPYC 9V74 VM, Linux x86-64, CPU 2, CPython 3.12.14, MLX 0.33.0, MLX-LM 0.32.2, Rust 1.100.1 release.
- Synthetic two-layer Qwen2 fixture with hidden width 32, four attention heads, two KV heads and 257 vocabulary entries. Weight SHA-256 is `cee7809b4bdafe99fa50920fb22c280a28b66f16111144050046f2c51abfff67`. Use the same weights on both sides. A new fixture may yield different token IDs.
- One group, one row, input IDs 1 through 8, greedy sampling, no stop IDs, 256-token chunk. Time the first step through the last output, including prefill, decoding and memory readings after steps. Exclude process startup, model loading, insertion, cleanup and scheduling.
- Four processes run sequentially in Rust, Python, Python, Rust order. Each warms up with one generation and measures five more. Pair by ordinal within each block. No samples removed.

| Pair | Python ns | Rust adapter ns |
|---:|---:|---:|
| 1 | 91124902 | 54933670 |
| 2 | 74426434 | 64985684 |
| 3 | 267192996 | 57749434 |
| 4 | 90058612 | 227245875 |
| 5 | 74120810 | 104874904 |
| 6 | 54997175 | 53546220 |
| 7 | 53779286 | 60188266 |
| 8 | 60075749 | 62636559 |
| 9 | 74359660 | 64549426 |
| 10 | 47666835 | 73118431 |

## Repeat

Use the Python engine revision 0ec764c7 in a sibling directory named python. Set MODEL to the local model directory and MLX_PYTHON to the absolute path of the interpreter with MLX installed.

```bash
cargo build --release --example decode
export MODEL MLX_PYTHON
python_sample() {
  PYTHONPATH=../python/src taskset -c 2 "$MLX_PYTHON" -B -c 'from pathlib import Path
from time import perf_counter_ns
from engine_app.backends.mlx.backend import MlxBackend
from engine_app.contracts.backend import RowSpec
from engine_app.contracts.requests import ModelRef
import os
b=MlxBackend()
b.load(ModelRef("tiny","mlx",Path(os.environ["MODEL"]),"local"),{})
for n in range(6):
    b.create_group(1)
    b.add_row(1,RowSpec(1,(1,2,3,4,5,6,7,8),32))
    b.measure()
    tokens=[]
    start=perf_counter_ns()
    for _ in range(40):
        step=b.step(1,256)
        b.measure()
        for row in step.rows:
            tokens.extend(row.tokens)
        if len(tokens)>=32:
            break
    ns=perf_counter_ns()-start
    assert len(tokens)==32
    if n:
        print([ns,tokens])
    b.destroy_group(1)
b.close()'
}
rust_sample() {
  taskset -c 2 target/release/examples/decode "$MODEL"
}
rust_sample
python_sample
python_sample
rust_sample
```
