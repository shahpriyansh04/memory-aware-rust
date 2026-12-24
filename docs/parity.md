# Rust implementation compared with the reference

Reference revision `548805165d38466c8437b67324731037de26fb3c`. This review covers the fifteen implemented packages at that revision. It compares responsibilities and selected observable behaviors. A passing Rust test count cannot establish equivalence to every reference test.

| Area | Rust implementation and verification | Remaining difference or verification |
|---|---|---|
| 01 Contracts | Build-time command and route registries, typed messages, length framing and discovery tests | The internal API uses Rust types. Cross-language worker interchange has limited coverage. |
| 02 Scheduling | Weighted service classes, grouping, padding checks, bypass protection, admission and recovery tests | No exhaustive comparison of decisions for arbitrary arrival sequences. |
| 03 Memory | Dense and cell pricing, reservation lifetime, peak checks and calibration lookup | The live worker uses dense caches and one unified memory pool. |
| 04 MLX | Qwen2 loading, batched generation, row removal and tiny checkpoint tests | Model operations still call MLX-LM through Python. The Rust scheduler and HTTP server work without Python in fake mode. |
| 05 Replay | Five workloads, saved arrivals, FIFO comparison and paired runs | Random generation differs. Replay the same resolved input for comparisons. |
| 06 Platform | macOS pressure readings, footprint and capacity helpers, simulated sensors | CI builds on macOS. Physical pressure behavior on the target Mac remains unverified. |
| 07 Engine | Tokenization, bounded waiting, grouping, cancellation and release | Large-model memory behavior and sustained concurrency still need measurement. |
| 08 Proof | Proof runner and earlier Linux CPU pilot results linked in the README | Hardware gate G1 remains open. The historical pilot excludes the HTTP path. |
| 09 Worker | Child process, framing, heartbeats, restart, failure propagation and drain | No exhaustive fault injection across all protocol states. |
| 10 Chat | Loopback OpenAI endpoints, validation, streaming, queue events, usage, error envelopes and cancellation | Stream byte accounting estimates framing overhead. |
| 11 Security and settings | Key creation, revocation, scope and local-origin checks, TOML and budget constraints | Private key storage requires Unix. Windows CI covers portable components. The Rust data directory is separate. |
| 12 Catalog | Model metadata, pinned file sizes and digests, resumable pull, list, resolution and removal | Offline tests exercise integrity and unsafe paths. Full network downloads have not been exercised. Only MLX has a live model adapter. |
| 13 Operator | Request ownership, status, cancellation, phase durations and history | No exhaustive field-by-field telemetry comparison under real model load. |
| 14 Page | Embedded monitor and playground. Headless Chromium exercised narrow layouts, keyboard navigation, stale data and cancellation with mocked responses. | Live browser use on the reference Mac remains unverified. |
| 15 Integration | Service CLI, per-shape calibration, startup validation, simulated pressure and HTTP exercises | Calibration measures one chosen shape per run and retains compatible earlier points. The simulated model has fixed costs. Hardware gate G2 remains open. |

## Verification method

The unmodified reference suite ran in an isolated Linux snapshot with 1,191 passes and 96 skips. For service compatibility, the reference test harness launched the Rust executable and recognized the Rust worker process name. The API, demonstration and failure assertions were unchanged. The calibration prerequisite for the reference-only simulated catalog alias was excluded because the built-in Rust fake model requires no measured file. Real MLX calibration and lookup use the model directory and revision.

A separate Linux CPU smoke run calibrated the tiny fixture for two rows and 512 positions. The service became ready, served a request with 20 prompt tokens and eight completion tokens, and exited cleanly on interrupt. This checks the integration path only. The production comparison requires the same hardware, model, request data and runtime versions for both services.

All 29 selected service tests passed against the Rust debug binary on Linux. These covered OpenAI and curl clients, streaming and disconnects, slow readers, key revocation, queue limits, pressure recovery, worker death, shutdown and output privacy. The reference suite and these 29 checks serve different purposes and should be reported separately.
