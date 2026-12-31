# Build, install and verify the Rust engine

## Package from a checkout

Use a current stable Rust toolchain and build on the destination operating system. A release package contains the four executables, the locked dependency list and license inventory, file checksums, and per-user install and verification scripts. The fake backend works offline without Python. Real models still require the matching backend runtime and weights on the machine. Packaging does not bundle Python, third-party model libraries, GPU drivers or weights.

On Linux and macOS run `sh packaging/build.sh`. The output directory defaults to `target/packages`. To sign the archive, set `GPG_SIGN_KEY` to your signing key ID. On macOS `MAC_SIGN_ID` selects an existing codesigning identity for each executable. Unsigned archives carry the label `UNSIGNED`.

On Windows run `.\packaging\build.ps1` in PowerShell. Set `MA_SIGN_THUMBPRINT` to an existing code-signing certificate in the current user's personal store for signed executables. Signing is optional. These portable archives have no system installer, elevation requirement or automatic PATH change.

## Install or remove

Verify the release archive's SHA-256 against a trusted release digest before extracting. On Linux use `sha256sum -c FILE.tar.gz.sha256` in the archive directory. On macOS use `shasum -a 256 -c FILE.tar.gz.sha256`. If the publisher supplied a detached signature, verify it with `gpg --verify FILE.tar.gz.asc FILE.tar.gz` and check the signer's fingerprint. On Windows compare `(Get-FileHash FILE.zip).Hash` to the digest. A checksum shipped next to a package only detects accidental corruption unless authenticated separately.

Stop running instances before changing the installation. In the extracted package:

| Action | Linux and macOS | Windows PowerShell |
|---|---|---|
| Verify in a disposable directory | `sh check.sh` | `.\check.ps1` |
| Check upgrade from an older extracted package | `sh check.sh /absolute/path/to/older` | `.\check.ps1 -Previous C:\older` |
| Install or upgrade | `sh install.sh` | `.\install.ps1` |
| Remove executables | `sh install.sh remove` | `.\install.ps1 -Action Remove` |
| Default executable directory | `$HOME/.local/bin` | `$env:LOCALAPPDATA\Programs\memory-aware-rust` |

Set `MA_PREFIX` on Unix or pass `-Prefix` on Windows to select a different destination. The installer checks file ownership against its previous manifest and leaves model data, settings and key files alone. Keep the package to uninstall. To free model storage, use `memory-aware list` and `memory-aware remove ALIAS` for individual aliases before uninstalling. The disposable check verifies a loopback service with a simulated model. Run it with networking disabled to verify offline setup.

## First completion

Place the executable directory on PATH or use absolute executable paths. Run `memory-aware key show-admin` once and keep the printed key private. Create a chat key with `memory-aware key create demo --class normal`, then run `memory-aware serve fake --port 9000`. Open http://127.0.0.1:9000/ and use the operator key for the monitor. Use the demo key in an OpenAI-compatible application with base URL `http://127.0.0.1:9000/v1` and model `fake`. Responses are deterministic test data. Use `memory-aware doctor` and `memory-aware catalog` before choosing a real backend. Stop the server with Ctrl+C.

## Acceptance runner

Use the [final tests](final-tests.md) for gate results that can be compared with the Python project. The older runner below has its own traces and limits: another mixed trace, a pause of 120 seconds and 24 hours of endurance.

From source run `cargo build --release --locked --bins` and put `target/release` on PATH. Run these commands from the same checkout to tie evidence to a revision.

```sh
acceptance --quick --out target/checks --seconds 5
acceptance --quick --out target/checks --seconds 5 --again pressure
acceptance --full --parts g4_load --out target/load
```

The first command runs a five-second endurance trial, scheduling checks and a service with temporary keys and a separate home directory. With no duration override, quick mode uses 60 seconds. The load phase measures 300 decisions in quick mode and 6,000 in full mode. The runner checks at least 64 active rows and 1,000 queued requests before each timed tick. Dense and cell layouts alternate across engines. Timing includes the fake backend step and provides an upper bound on scheduling latency. The reported p99 is the smallest time covering at least 99% of samples. The decision threshold is 5 ms. Serialization, first ticks and budget previews are reported separately.

`report.json` and `report.md` are rewritten after each selected part. The named subdirectory for each fingerprint contains the evidence. A change of build, revision, machine or settings gives a new fingerprint. Rerun the same command to reuse completed results. Use `--again NAME` to repeat a failure. Incomplete jobs and unqualified checks are retried. Checks against an external service always run again. The service check reevaluates the client record on each invocation. Only complete three-system proof rounds are reused, and interrupted endurance runs start from zero. Results from the current invocation determine the exit code. A zero exit means no attempted check failed. Review `not_tested` separately.

### Real service and hardware evidence

Use an otherwise idle, dedicated loopback service. Provide the operator key in `ACCEPT_ADMIN`, plus three different client keys in `ACCEPT_EDITOR`, `ACCEPT_CHAT` and `ACCEPT_REVIEW` for the interactive, normal and background classes. Avoid recording keys in the shell history. Set `--port` and `--model` together. The runner sends requests only to 127.0.0.1 and disables HTTP proxying and redirects. It never injects pressure into an externally managed service.

```sh
acceptance --full --port 9000 --model coder-7b --parts g2_service memory g3_platforms --out target/service
acceptance --quick --parts g1_proof --model-dir "$MLX_MODEL" --out target/proof-smoke
```

Only use `--reference` when the 16 GB M4 MacBook Air is on external power, using Metal and the default 7B model at the pinned revision. Verify the same machine conditions before resuming. Stop other heavy workloads. The runner checks hardware identifiers. The runner requires the installed catalog revision for each qualifying model and checks request ownership across distinct client keys. Confirm power mode and real client usage separately.

```sh
acceptance --full --reference --model-dir "$MLX_MODEL" --port 9000 --model coder-7b --out target/reference
```

The full invocation can run for longer than a day. For G1 alone stop the HTTP server and select `--parts g1_proof` to avoid competing for memory. Five rounds per trace compare Rust, FIFO and MLX-LM with a 120-second pause between rounds. The mixed trace uses six seconds as its mean gap. The tiny fixture only qualifies for a smoke check.

For G2, create `clients.toml` inside the output directory after trying an editor extension and a chat app. Replace the placeholders with the fingerprint from the corresponding report and the names and versions you verified. Set the boolean to true only after separately verifying offline operation and worker recovery.

```toml
fingerprint = "fingerprint from report.json"
editor = ""
chat = ""
offline_and_recovery_verified = false
```

For G3 run the real service checks on Linux, macOS and Windows at one revision. Use `acceptance --combine LINUX_JSON MACOS_JSON WINDOWS_JSON` with the three per-machine `g3_platforms.json` files. This verifies local service evidence. Device pressure and accelerated backend testing remain separate.

G4 endurance requires 86,400 seconds of continuous mixed requests. The runner warms the service, compares medians of twelve idle memory readings, checks that requests, groups and reservations drain, and appends periodic evidence to a new progress file. The threshold is 2% change. These measurements use service pool accounting. Independent process RSS, fault injection, native sleep detection, power transitions and physical pressure need separate verification. Simulated runs and shortened durations cannot certify hardware gates.
