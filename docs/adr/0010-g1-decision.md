# G1 remains open

The Linux CPU smoke run exercised the adaptive engine, FIFO and upstream MLX-LM on a small synthetic checkpoint. Each finished four requests with matching outputs. The short run included compilation contention. It cannot establish speed or memory improvements on Metal.

Run the release proof binary with the local default 7B model on an M4 MacBook Air with 16 GB and record power mode, model revision, system and dependency versions. Retain failed runs. Only pass --reference when these conditions hold.

```sh
cargo build --locked --release --bins
target/release/proof "$MODEL" all 5 > proof.jsonl
target/release/gate --reference < proof.jsonl
```

Defer any release decision until these results are available. The worker is experimental pending that decision.
