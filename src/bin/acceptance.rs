//! Resumable service checks. Only explicit --full runs may exercise a 24-hour workload.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

#[path = "acceptance/load.rs"]
mod load;
#[path = "acceptance/service.rs"]
mod service;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const PARTS: [&str; 8] = [
    "correctness",
    "g1_proof",
    "g2_service",
    "memory",
    "pressure",
    "g3_platforms",
    "g4_load",
    "g4_endurance",
];
const HELP: &str = "acceptance [--quick | --full] [--out DIR] [--parts NAME ...] [--again NAME ...]
 [--port PORT --model ALIAS] [--model-dir DIR] [--reference] [--seconds N]
 [--combine PLATFORM_JSON PLATFORM_JSON PLATFORM_JSON]
Defaults to isolated, simulated quick checks. See docs/acceptance.md for evidence requirements.";

struct Options {
    out: PathBuf,
    parts: Vec<String>,
    again: Vec<String>,
    quick: bool,
    reference: bool,
    port: Option<u16>,
    model: String,
    dir: Option<PathBuf>,
    seconds: u64,
}
fn options(args: Vec<String>) -> Result<Options> {
    let mut args = args.into_iter().peekable();
    let mut out = PathBuf::from("bench-results/final");
    let (mut mode, mut reference, mut port, mut model, mut dir, mut seconds) =
        (None, false, None, None, None, None);
    let (mut parts, mut again) = (vec![], vec![]);
    while let Some(a) = args.next() {
        match &*a {
            "--out" => out = args.next().ok_or("missing output directory")?.into(),
            "--full" | "--quick" => {
                if mode.replace(a == "--quick").is_some() {
                    return Err("select one run mode".into());
                }
            }
            "--port" => port = Some(args.next().ok_or("missing port")?.parse()?),
            "--model" => model = args.next(),
            "--model-dir" => {
                dir = Some(fs::canonicalize(
                    args.next().ok_or("missing model folder")?,
                )?)
            }
            "--seconds" => seconds = Some(args.next().ok_or("missing duration")?.parse()?),
            "--reference" => reference = true,
            "--parts" | "--again" => {
                let list = if a == "--parts" {
                    &mut parts
                } else {
                    &mut again
                };
                let start = list.len();
                while args.peek().is_some_and(|s| !s.starts_with("--")) {
                    let name = args.next().unwrap();
                    if !PARTS.contains(&name.as_str()) {
                        return Err(format!("unknown part {name}").into());
                    }
                    list.push(name);
                }
                if start == list.len() {
                    return Err("missing part name".into());
                }
            }
            _ => return Err(HELP.into()),
        }
    }
    let quick = mode.unwrap_or(true);
    let seconds = seconds.unwrap_or(if quick { 60 } else { 86400 });
    if seconds == 0 || (quick && seconds > 600) || seconds > 86400 {
        return Err("duration outside mode limits".into());
    }
    if port.is_some() != model.is_some() || port == Some(0) {
        return Err("use --port and --model together".into());
    }
    if reference && quick {
        return Err("--reference requires --full".into());
    }
    if parts.is_empty() {
        parts = PARTS.iter().map(|s| s.to_string()).collect();
    }
    if again.iter().any(|p| !parts.contains(p)) {
        return Err("--again must name selected parts".into());
    }
    Ok(Options {
        out,
        parts,
        again,
        quick,
        reference,
        port,
        model: model.unwrap_or("fake".into()),
        dir,
        seconds,
    })
}

fn binary(name: &str) -> Result<PathBuf> {
    let exe = env::current_exe()?;
    Ok(exe.with_file_name(format!("{name}{}", env::consts::EXE_SUFFIX)))
}
fn command(name: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(name).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}
fn identity(opts: &Options) -> Result<(String, Value)> {
    let mac = cfg!(target_os = "macos")
        && command("sysctl", &["-n", "hw.model"]).as_deref() == Some("Mac16,13")
        && command("sysctl", &["-n", "machdep.cpu.brand_string"]).as_deref() == Some("Apple M4")
        && command("sysctl", &["-n", "hw.memsize"]).as_deref() == Some("17179869184");
    let commit = command("git", &["rev-parse", "HEAD"]);
    let machine = command("hostname", &[]).unwrap_or_default();
    let facts = json!({"os":env::consts::OS,"arch":env::consts::ARCH,"commit":commit,"reference_mac":mac,
        "machine":format!("{:x}",Sha256::digest(machine)),"quick":opts.quick,"seconds":opts.seconds,
        "port":opts.port,"model":opts.model,"confirmed":opts.reference,"version":env!("CARGO_PKG_VERSION")});
    let mut hash = Sha256::new();
    hash.update(facts.to_string());
    for path in [
        env::current_exe()?,
        binary("memory-aware")?,
        binary("proof")?,
        binary("gate")?,
    ] {
        if path.is_file() {
            std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
        }
    }
    if let Some(path) = &opts.dir {
        hash.update(path.as_os_str().as_encoded_bytes());
        let mut entries = fs::read_dir(path)?.collect::<std::io::Result<Vec<_>>>()?;
        entries.sort_by_key(|f| f.file_name());
        for f in entries {
            hash.update(f.file_name().as_encoded_bytes());
            let m = f.metadata()?;
            hash.update(format!("{}{:?}", m.len(), m.modified()?));
        }
    }
    Ok((format!("{:x}", hash.finalize()), facts))
}
fn write(path: &Path, data: impl AsRef<[u8]>) -> Result<()> {
    let tmp = path.with_extension(format!("{}.tmp", rand::random::<u64>()));
    let mut file = fs::File::create_new(&tmp)?;
    file.write_all(data.as_ref())?;
    file.sync_all()?;
    drop(file);
    fs::rename(tmp, path)?;
    Ok(())
}
fn outcome(status: &str, reason: &str, measurements: Value) -> Value {
    json!({"status":status,"reason":reason,"measurements":measurements})
}
fn missing(reason: &str) -> Value {
    outcome("not_tested", reason, Value::Null)
}
fn proof(opts: &Options, path: &Path, reference: bool) -> Result<Value> {
    let Some(model) = &opts.dir else {
        return Ok(missing("Provide a local MLX model directory."));
    };
    if !opts.quick
        && (!reference
            || memory_aware::catalog::installed_revision(model, "coder-7b", "mlx").is_none())
    {
        return Ok(missing(
            "G1 requires a confirmed reference Mac, model and power conditions.",
        ));
    }
    fs::create_dir_all(path)?;
    let traces: &[&str] = if opts.quick {
        &["smoke"]
    } else {
        &["mixed", "uniform", "padding-heavy"]
    };
    let mut rounds = 0;
    let mut complete = Vec::new();
    for trace in traces {
        for index in 0..if opts.quick { 1 } else { 5 } {
            let file = path.join(format!("{trace}-{index}.jsonl"));
            if !file.exists() {
                if rounds > 0 && !opts.quick {
                    std::thread::sleep(Duration::from_secs(120))
                }
                let run = Command::new(binary("proof")?)
                    .arg(model)
                    .args([*trace, "1", "--start", &index.to_string()])
                    .output()?;
                if !run.status.success() {
                    return Err(format!("proof failed for {trace} round {index}").into());
                }
                let records = String::from_utf8(run.stdout)?;
                let rows = records
                    .lines()
                    .map(serde_json::from_str::<Value>)
                    .collect::<serde_json::Result<Vec<_>>>()?;
                if rows.len() != 3
                    || rows
                        .iter()
                        .any(|r| r["run"] != index || r["trace"] != *trace)
                {
                    return Err("incomplete proof round".into());
                }
                write(&file, records)?;
            }
            let records = fs::read_to_string(file)?;
            for line in records.lines() {
                let row: Value = serde_json::from_str(line)?;
                if row["complete"] != true {
                    return Err(format!("incomplete requests in {trace} round {index}").into());
                }
            }
            complete.extend_from_slice(records.as_bytes());
            rounds += 1;
        }
    }
    if opts.quick {
        return Ok(outcome(
            "not_tested",
            "Smoke round completed without hardware qualification.",
            json!({"rounds":rounds}),
        ));
    }
    let source = path.join("paired.jsonl");
    write(&source, complete)?;
    let gate = Command::new(binary("gate")?)
        .arg("--reference")
        .stdin(fs::File::open(source)?)
        .output()?;
    let metrics: Value = serde_json::from_slice(&gate.stdout)?;
    let state = match metrics["verdict"].as_str() {
        Some("pass") => "passed",
        Some("fail") => "failed",
        _ => "not_tested",
    };
    Ok(outcome(state, "Paired proof measurements.", metrics))
}
fn evaluate(
    part: &str,
    opts: &Options,
    path: &Path,
    key: &str,
    facts: &Value,
    service: &mut Option<service::Service>,
) -> Result<Value> {
    let reference = opts.reference && facts["reference_mac"] == true && !cfg!(debug_assertions);
    match part {
        "correctness" => {
            let mut cases = 0;
            for name in [
                "mixed",
                "uniform",
                "padding-heavy",
                "three-class",
                "overload",
            ] {
                for fifo in [true, false] {
                    let r = memory_aware::bench::run(name, 951, fifo)?;
                    if (r.failed > 0) != (name == "overload")
                        || r.results.iter().any(|r| r.status.is_empty())
                    {
                        return Err(format!("unexpected ending for {name}").into());
                    }
                    cases += 1;
                }
            }
            Ok(outcome(
                "passed",
                "Simulated trace checks only. Real token parity requires backend tests.",
                json!({"cases":cases}),
            ))
        }
        "g1_proof" => proof(opts, path, reference),
        "g4_load" => {
            let data = load::run(opts.quick)?;
            let state = if opts.quick || !reference {
                "not_tested"
            } else if data["decision_time_passed"] == true {
                "passed"
            } else {
                "failed"
            };
            Ok(outcome(
                state,
                "Timed full fake-engine ticks. Qualification requires full mode on the reference machine.",
                data,
            ))
        }
        "g4_endurance" if !opts.quick && opts.port.is_none() => Ok(missing(
            "Full endurance requires a dedicated running service.",
        )),
        "pressure" if opts.port.is_some() => Ok(missing(
            "The runner never injects pressure into an external service.",
        )),
        _ => {
            if service.is_none() {
                *service = Some(service::Service::open(opts)?);
            }
            let server = service.as_ref().unwrap();
            let real =
                opts.port.is_some() && !opts.quick && server.qualified(part != "g3_platforms")?;
            match part {
                "g2_service" => {
                    let mut metrics = server.smoke()?;
                    let clients = fs::read_to_string(opts.out.join("clients.toml"))
                        .ok()
                        .and_then(|s| toml::from_str::<Value>(&s).ok())
                        .unwrap_or(Value::Null);
                    let recorded = clients["fingerprint"] == key
                        && ["editor", "chat"].iter().all(|name| {
                            clients[*name]
                                .as_str()
                                .is_some_and(|s| !s.trim().is_empty())
                        });
                    metrics["client_evidence"] = json!(recorded);
                    let verified = reference
                        && real
                        && recorded
                        && clients["offline_and_recovery_verified"] == true;
                    Ok(outcome(
                        if verified { "passed" } else { "not_tested" },
                        "Checked HTTP and key isolation. Full G2 needs two real clients, offline and recovery evidence.",
                        metrics,
                    ))
                }
                "memory" => Ok(outcome(
                    "passed",
                    "Concurrent work drained with zero reservations.",
                    server.smoke()?,
                )),
                "pressure" => Ok(outcome(
                    "passed",
                    "Isolated simulated pressure and recovery.",
                    server.pressure()?,
                )),
                "g3_platforms" => {
                    let mut m = server.smoke()?;
                    m["platform"] = facts["os"].clone();
                    m["commit"] = facts["commit"].clone();
                    m["real_service"] = json!(real);
                    Ok(outcome(
                        "not_tested",
                        "Local service check. Combine real service evidence for the same revision from three platforms.",
                        m,
                    ))
                }
                "g4_endurance" => {
                    let m = server.endurance(opts.seconds, path)?;
                    let state = if !(real
                        && reference
                        && opts.seconds == 86400
                        && m["change_percent"].is_number())
                    {
                        "not_tested"
                    } else if m["change_percent"].as_f64().unwrap() <= 2.0 {
                        "passed"
                    } else {
                        "failed"
                    };
                    Ok(outcome(
                        state,
                        "Idle pool memory before and after mixed work. Full qualification requires 24 hours.",
                        m,
                    ))
                }
                _ => Err("unknown part".into()),
            }
        }
    }
}
fn report(root: &Path, out: &Value) -> Result<()> {
    let mut md = format!(
        "# Acceptance summary\n\nRun fingerprint `{}`\n\n",
        out["fingerprint"].as_str().unwrap()
    );
    for part in PARTS {
        let p = &out["parts"][part];
        if p.is_null() {
            continue;
        }
        md.push_str(&format!(
            "## {part} · {}\n\n{}\n\n",
            p["status"].as_str().unwrap_or("unknown"),
            p["reason"].as_str().unwrap_or("")
        ));
    }
    write(&root.join("report.json"), serde_json::to_vec_pretty(out)?)?;
    write(&root.join("report.md"), md)
}
fn combine(files: &[String]) -> Result<()> {
    if files.len() != 3 {
        return Err("three platform evidence files required".into());
    }
    let mut platforms = std::collections::BTreeSet::new();
    let mut commit = None;
    for file in files {
        let p: Value = serde_json::from_slice(&fs::read(file)?)?;
        let m = &p["measurements"];
        let head = m["commit"]
            .as_str()
            .filter(|s| s.len() == 40)
            .ok_or("missing revision")?;
        if commit.get_or_insert(head.to_string()) != head
            || m["real_service"] != true
            || m["ledger_empty"] != true
            || m["streaming"] != true
            || m["keys_isolated"] != true
            || !platforms.insert(m["platform"].as_str().unwrap_or_default().to_owned())
        {
            return Err("inconsistent service evidence".into());
        }
    }
    if !["macos", "windows", "linux"]
        .iter()
        .all(|s| platforms.contains(*s))
    {
        return Err("missing platform".into());
    }
    println!(
        "{}",
        json!({"revision":commit,"platforms":platforms,"service_checks":"passed","g3":"hardware checks still required"})
    );
    Ok(())
}
fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if args.first().is_some_and(|s| s == "--help") {
        println!("{HELP}\n{}", PARTS.join(" "));
        return Ok(());
    }
    if args.first().is_some_and(|s| s == "--combine") {
        return combine(&args[1..]);
    }
    let opts = options(args)?;
    fs::create_dir_all(&opts.out)?;
    let lock = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(opts.out.join(".lock"))?;
    fs2::FileExt::try_lock_exclusive(&lock)
        .map_err(|_| "acceptance already running in this directory")?;
    let (key, facts) = identity(&opts)?;
    let root = opts.out.join(&key);
    fs::create_dir_all(&root)?;
    let mut report_data = json!({"fingerprint":key,"facts":facts,"parts":{}});
    let mut service = None;
    let mut failed = false;
    for part in PARTS {
        if !opts.parts.iter().any(|v| v == part) {
            continue;
        }
        let file = root.join(format!("{part}.json"));
        let folder = root.join(part);
        let repeat = opts.again.iter().any(|v| v == part)
            || (opts.port.is_some() && !matches!(part, "correctness" | "g1_proof" | "g4_load"));
        if repeat && folder.exists() {
            fs::rename(
                &folder,
                root.join(format!("{part}-old-{:016x}", rand::random::<u64>())),
            )?;
        }
        let prior = fs::read(&file)
            .ok()
            .and_then(|v| serde_json::from_slice::<Value>(&v).ok());
        let result = if !repeat
            && part != "g2_service"
            && prior
                .as_ref()
                .is_some_and(|r| r["status"] == "passed" || r["status"] == "failed")
        {
            prior.unwrap()
        } else {
            fs::create_dir_all(&folder)?;
            evaluate(part, &opts, &folder, &key, &facts, &mut service)
                .unwrap_or_else(|e| outcome("failed", &e.to_string(), Value::Null))
        };
        failed |= result["status"] == "failed";
        eprintln!("{part} {}", result["status"]);
        write(&file, serde_json::to_vec_pretty(&result)?)?;
        report_data["parts"][part] = result;
        report(&opts.out, &report_data)?;
    }
    if failed {
        return Err("one or more acceptance checks failed".into());
    }
    Ok(())
}

#[test]
fn options_fail_closed() {
    for flags in [
        "--quick --full",
        "--seconds 0",
        "--seconds 86400",
        "--port 123",
        "--parts typo",
        "--reference",
    ] {
        assert!(options(flags.split_whitespace().map(str::to_string).collect()).is_err());
    }
    assert_eq!(options(vec!["--full".into()]).unwrap().seconds, 86400);
}
