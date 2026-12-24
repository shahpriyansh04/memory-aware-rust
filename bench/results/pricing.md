# Cache pricing on Linux x86-64

The median of five runs was **1,340.38 ms in Python and 8.82 ms in Rust** (152× ratio of medians). All ten runs summed to 293087477760000 bytes. This is a microbenchmark of layout arithmetic, with no model execution. The Python API allocates a per-pool dictionary, while the Rust API returns a stack value. Results include each language's loop and these different API costs.

Each run prices 512,000 prebuilt groups, half dense (256-token blocks) and half cell-based (one-token blocks). Groups have 1–8 rows, varying prompts and 256-token reply limits. Cache cost is 28,672 bytes per token. Each process warms up with 20 rounds before timing 1,000 rounds. Pairs alternate execution order, starting with Python. The shared VM showed large timing variation, especially for short Rust samples. Treat the ratio as indicative only.

| Pair | Python ns | Rust ns |
|---:|---:|---:|
| 1 | 1056973668 | 5193095 |
| 2 | 1076070854 | 5078644 |
| 3 | 1472968256 | 45487082 |
| 4 | 1976962624 | 8823438 |
| 5 | 1340376791 | 47839672 |

## Repeat

AMD EPYC 9V74 VM, CPU 1, Rust 1.100.1 release and CPython 3.12.14. Set up the original engine at revision 0ec764c7 in a sibling directory named python with its virtual environment and package installed. From the Rust checkout run

```bash
cargo build --release --example pricing
python_sample() {
  taskset -c 1 ../python/.venv/bin/python -B -c 'from engine_app.memory.model import LayoutMemoryModel
from engine_app.memory.calibration import CalibrationTable
from engine_app.contracts.memory import GroupShape,CacheGeometry,RowShape
from time import perf_counter_ns
models=[LayoutMemoryModel(CacheGeometry(k,28672,b,"gpu"),CalibrationTable("unused"),"host" if k=="cells" else None) for k,b in [("dense",256),("cells",1)]]
groups=[GroupShape(tuple(RowShape(1+(i*97+j*31)%8192,256) for j in range(i%8+1))) for i in range(256)]
def run(rounds):
    total=0
    for _ in range(rounds):
        for model in models:
            for group in groups:
                total+=model.reserved(group)["gpu"]
    return total
run(20)
start=perf_counter_ns()
total=run(1000)
print([perf_counter_ns()-start,total])'
}
rust_sample() {
  taskset -c 1 target/release/examples/pricing
}
for i in 1 2 3 4 5; do
  if ((i%2)); then python_sample; rust_sample; else rust_sample; python_sample; fi
done
```
