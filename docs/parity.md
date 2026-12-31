# Rust implementation compared with the reference

Reference revision `8ec59eddf25d4324756d9641ef9539ab88e1f149`. This review covers all 25 work packages at that revision. It compares responsibilities and selected observable behaviors. A passing Rust test count cannot establish equivalence to every reference test.

| Area | Rust implementation and verification | Remaining difference or verification |
|---|---|---|
| 01 Contracts | Build-time command and route registries, typed messages, length framing and discovery tests | The internal API uses Rust types. Cross-language worker interchange has limited coverage. |
| 02 Scheduling | Weighted service classes, grouping, padding checks, bypass protection, admission and recovery tests | `tests/compare_policy.py` found the same decision in 30,000 random states. Rust prices a request at the highest cost of all operations, Python only at those still to come. This matters only for tables with separate costs. |
| 03 Memory | Dense and cell pricing, reservation lifetime, peak checks and calibration lookup | MLX uses dense caches. GGUF uses a cell pool alongside the unified memory budget. |
| 04 MLX | Qwen2 loading, batched generation, row removal and tiny checkpoint tests | Model operations still call MLX-LM through Python. The Rust scheduler and HTTP server work without Python in fake mode. |
| 05 Replay | Five workloads, saved arrivals, FIFO comparison and paired runs | Random generation differs. Replay the same resolved input for comparisons. |
| 06 Platform | macOS pressure readings, footprint and capacity helpers, simulated sensors | CI builds on macOS. Physical pressure behavior on the target Mac remains unverified. |
| 07 Engine | Tokenization, bounded waiting, grouping, cancellation and release | A failed device step ends all requests in Rust and only its own group in Python. Large-model memory behavior and sustained concurrency still need measurement. |
| 08 Proof | Proof runner and earlier Linux CPU pilot results linked in the README | Hardware gate G1 remains open. The historical pilot excludes the HTTP path. |
| 09 Worker | Child process, framing, heartbeats, restart, failure propagation and drain | No exhaustive fault injection across all protocol states. |
| 10 Chat | Loopback OpenAI endpoints, validation, streaming, queue events, usage, error envelopes and cancellation | Stream byte accounting estimates framing overhead. |
| 11 Security and settings | Key creation, revocation, scope and local-origin checks, TOML and budget constraints | Windows uses protected ACLs. Unix uses private files. The Rust data directory is separate. |
| 12 Catalog | Model metadata, pinned file sizes and digests, resumable pull, list, resolution and removal | Offline tests exercise integrity and unsafe paths. Full network downloads have not been exercised. |
| 13 Operator | Request ownership, status, cancellation, phase durations and history | No exhaustive field-by-field telemetry comparison under real model load. |
| 14 Page | Embedded monitor and playground. Headless Chromium exercised narrow layouts, keyboard navigation, stale data and cancellation with mocked responses. | Live browser use on the reference Mac remains unverified. |
| 15 Integration | Service CLI, per-shape calibration, startup validation, simulated pressure and HTTP exercises | Calibration measures all sizes the limits allow, like the reference, and keeps compatible earlier points. Rust does not raise the measured costs while it serves. The simulated model has fixed costs. Hardware gate G2 remains open. |
| 16 llama.cpp | GGUF CPU generation, grouped decoding, cache cell sizing and reuse via llama-cpp-python 0.3.38 | NVIDIA offload and NVML accounting remain open. |
| 17 Linux | Cgroup v1/v2 capacity and availability, stall readings and process memory | Container namespace combinations still need independent verification. |
| 18 Windows | Native memory notifications, commit data, private ACLs and process support | Physical pressure and device behavior remain unverified. |
| 19 Cross-platform | Three-OS CI, local service checks and evidence aggregation | G3 requires real platform and hardware evidence. |
| 20 Several workers | Weighted memory shares, serialized loading, per-model routing and independent restart | Separate GPU and host sharing have simulated coverage only. |
| 21 Live controls | Operator page and endpoints for class changes, versioned pause and resume, budget preview and apply | Live changes support a unified pool. Worker restarts preserve the applied budget. A full restart reads the settings file. |
| 22 Observability | Operator-only metrics, limited label sets and diagnostic exports | Tests cover known privacy markers and label growth. |
| 23 Load and endurance | Decision times on the load of the reference, and its service endurance test with the Rust service | The 8-hour run and G4 measurements on the reference machine remain open. |
| 24 Packaging | Per-user archives, installation, upgrade checks and removal | Real inference requires separately installed runtime libraries and model weights. Signing requires publisher credentials. |
| 25 Acceptance | The [final tests of the reference](final-tests.md), and the older [acceptance runner](acceptance.md) | Hardware qualification and independent first-use trials remain open. |

## Verification method

The service comparison uses the reference test harness with the Rust executable and worker process name substituted. The 44 simulated service checks passed on Linux, including multi-model restart, live controls, stalled clients, pressure, cancellation and privacy. A separate live metrics test also passed. The reference revision above changed only the browser test launcher since the service tests were run.

Two additional CPU smoke tests calibrated tiny local models, started the HTTP service and generated eight tokens each. MLX used 20 prompt tokens and llama.cpp used 21. These fixtures exercise the backend paths. Their different tokenizers and weights preclude a speed comparison. The earlier paired benchmark is documented in the [README](../README.md).
