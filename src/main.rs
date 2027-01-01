use memory_aware::{
    COMMANDS, app, bench, calibration, catalog, platform,
    protocol::{Message, Model},
    security, worker,
};
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2)
    }
}
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let arg = |i: usize| args.get(i).map(String::as_str).unwrap_or("");
    let seed = || match arg(2) {
        "" | "--fifo" => Ok(1),
        s => s.parse::<u64>(),
    };
    let fifo = args.iter().any(|a| a == "--fifo");
    let usage = "usage: memory-aware catalog | list | pull ALIAS | remove ALIAS | key | doctor | calibrate ALIAS [--fresh] | serve ALIAS [--port PORT] [--budget MiB] [--config FILE] | version | worker | trace NAME [SEED] | bench NAME [SEED] [--fifo] | replay FILE [--fifo]";
    match arg(0) {
        "version" if COMMANDS.contains(&"version") => println!("{}", env!("CARGO_PKG_VERSION")),
        "worker" => worker::run()?,
        "key" | "doctor" | "catalog" | "list" | "pull" | "remove" | "calibrate" | "serve" => {
            let data = platform::data_dir().ok_or("Missing user data directory")?;
            let root = data.join("models");
            if arg(0) == "key" {
                return Ok(security::key_cli(&data, &args[1..])?);
            }
            let option = |name: &str| {
                args.iter()
                    .rposition(|a| a == name)
                    .and_then(|i| args.get(i + 1))
                    .map(String::as_str)
            };
            let backend = option("--backend");
            if backend.is_some_and(|b| !matches!(b, "mlx" | "llamacpp")) {
                return Err("Unknown backend".into());
            }
            let default_backend = if cfg!(target_os = "macos") {
                "mlx"
            } else {
                "llamacpp"
            };
            if matches!(arg(0), "catalog" | "list" | "pull" | "remove") {
                return catalog::command(
                    &root,
                    arg(0),
                    arg(1),
                    backend.or_else(|| (arg(0) == "pull").then_some(default_backend)),
                );
            }
            if arg(0) == "doctor" {
                doctor(&data);
                println!(
                    "MLX available: {}",
                    std::process::Command::new(
                        std::env::var_os("MLX_PYTHON").unwrap_or_else(|| "python3".into())
                    )
                    .args(["-I", "-c", "import mlx.core, mlx_lm"])
                    .output()
                    .is_ok_and(|o| o.status.success())
                );
                println!(
                    "llama.cpp available: {}",
                    std::process::Command::new(
                        std::env::var_os("LLAMA_PYTHON").unwrap_or_else(|| "python3".into())
                    )
                    .args(["-I", "-c", "import llama_cpp"])
                    .output()
                    .is_ok_and(|o| o.status.success())
                );
                return catalog::command(&root, "list", "", None);
            }
            let local = std::path::Path::new(arg(1));
            let gguf = local.extension().is_some_and(|e| e == "gguf") && local.is_file();
            let explicit = (local.is_dir() || gguf) && !arg(1).is_empty();
            let alias = if explicit {
                arg(2)
            } else if arg(1).starts_with("--") {
                ""
            } else {
                arg(1)
            };
            let mut settings = serde_json::json!({});
            if !alias.is_empty() {
                settings["model"] = alias.into()
            }
            let legacy = if arg(0) == "calibrate" {
                ""
            } else if explicit {
                arg(4)
            } else if alias == "fake" {
                arg(2)
            } else {
                ""
            };
            if let Some(port) =
                option("--port").or_else(|| legacy.parse::<u16>().ok().map(|_| legacy))
            {
                settings["port"] = port.parse::<u16>()?.into();
            }
            if let Some(b) = option("--budget") {
                settings["budget"] = if b == "auto" {
                    b.into()
                } else {
                    let mib = b.parse::<u64>()?;
                    if mib < 1024 {
                        let total = if alias == "fake" {
                            24u64 << 30
                        } else {
                            platform::physical_bytes().ok_or("Cannot determine available memory")?
                        };
                        let pool = memory_aware::budgets::Capacity {
                            id: "unified",
                            kind: memory_aware::budgets::Kind::Unified,
                            total,
                            used_by_others: 0,
                        };
                        return Err(format!(
                            "Choose a budget from 1,024 to {} MiB.",
                            pool.allowed().1 / memory_aware::memory::MIB
                        )
                        .into());
                    }
                    mib.into()
                }
            }
            let file = if let Some(f) = option("--config") {
                let p = std::path::PathBuf::from(f);
                if !p.is_file() {
                    return Err("Settings file does not exist".into());
                }
                p
            } else {
                data.join("settings.toml")
            };
            let cfg = security::load_settings(&file, settings)?;
            let choices = if !alias.is_empty() || cfg.models.is_empty() {
                vec![security::ModelChoice {
                    alias: cfg.model.clone(),
                    weight: 1,
                }]
            } else {
                cfg.models
            };
            let mut models = Vec::new();
            for choice in &choices {
                let name = &choice.alias;
                let model = if explicit {
                    if arg(3).is_empty() {
                        return Err(usage.into());
                    }
                    Model {
                        alias: name.clone(),
                        path: std::path::absolute(arg(1))?.to_string_lossy().into_owned(),
                        revision: arg(3).into(),
                        backend: backend
                            .unwrap_or(if gguf { "llamacpp" } else { "mlx" })
                            .into(),
                    }
                } else if matches!(name.as_str(), "fake" | "fake-again") {
                    Model {
                        alias: name.clone(),
                        path: "fake".into(),
                        backend: "fake".into(),
                        revision: "0".into(),
                    }
                } else {
                    catalog::resolve(&root, name, backend.unwrap_or(default_backend))?
                };
                models.push(model);
            }
            use memory_aware::{
                budgets::{self, Capacity, Kind},
                memory::MIB,
            };
            let simulated = models.iter().all(|m| m.backend == "fake");
            if !simulated && models.iter().any(|m| m.backend == "fake") {
                return Err("Cannot mix simulated and physical devices".into());
            }
            let gpu = simulated && std::env::var_os("ENGINE_FAKE_GPU").is_some();
            let (budget, gpu_host) = if gpu {
                let caps = [
                    Capacity {
                        id: "gpu:0",
                        kind: Kind::Device,
                        total: 24576 * MIB,
                        used_by_others: 0,
                    },
                    Capacity {
                        id: "host",
                        kind: Kind::Host,
                        total: 24576 * MIB,
                        used_by_others: 0,
                    },
                ];
                let chosen = budgets::from_setting(&caps, &cfg.budget)
                    .map_err(|e| format!("Invalid budget for pool 'gpu:0'. {e}"))?;
                (chosen["gpu:0"], Some(chosen["host"]))
            } else {
                let chosen = match &cfg.budget {
                    serde_json::Value::String(s) if s == "auto" => None,
                    serde_json::Value::Number(n) => Some(n.as_u64().ok_or("Invalid budget")?),
                    serde_json::Value::Object(map) if map.len() == 1 => Some(
                        map.get("unified")
                            .and_then(|v| v.as_u64())
                            .ok_or("Expected unified pool")?,
                    ),
                    _ => return Err("Invalid memory budget".into()),
                };
                let wanted = chosen.map(|m| [("unified".into(), m * MIB)].into());
                (budgets::unified(simulated, wanted.as_ref())?, None)
            };
            let mut minimum = vec![];
            for m in &models {
                let weights = if simulated {
                    1024 * MIB
                } else {
                    budgets::weight_bytes(std::path::Path::new(&m.path))?
                };
                if models.len() == 1 {
                    budgets::check_weights(m, weights, budget)?;
                }
                let fixed = weights
                    .div_ceil(MIB)
                    .saturating_mul(MIB)
                    .saturating_add(256 * MIB);
                let mut floor = 1024 * MIB;
                loop {
                    let need = fixed.saturating_add(budgets::safety_margin(floor));
                    if need <= floor {
                        break;
                    }
                    floor = need;
                }
                minimum.push(floor);
            }
            if gpu_host.is_some_and(|host| host < 1024 * MIB * models.len() as u64) {
                return Err("Insufficient host budget for the selected models".into());
            }
            let plan = memory_aware::chat::Allocation {
                minimum,
                weights: choices.iter().map(|m| m.weight).collect(),
                total: budget,
                gpu_host,
                simulated,
                generation: 1,
            };
            let shares = plan.shares(budget)?;
            let simulated_table = data.join("simulated-costs-v1.json");
            if arg(0) == "calibrate" {
                if simulated {
                    std::fs::create_dir_all(&data)?;
                    if !simulated_table.exists() {
                        use std::io::Write;
                        platform::private_file(&simulated_table)?
                            .write_all(br#"{"weights_mib":1024,"block_tokens":256}"#)?;
                    }
                    println!("Recorded fixed simulated costs");
                    return Ok(());
                }
                let [model] = models.as_slice() else {
                    return Err("Choose one model to calibrate".into());
                };
                let chunk = cfg.limits["chunk_tokens"].as_u64().unwrap_or(256);
                let given = if explicit && !arg(4).is_empty() && !arg(4).starts_with("--") {
                    Some((arg(4).parse()?, arg(5).parse()?))
                } else if option("--positions").is_some() || option("--rows").is_some() {
                    Some((
                        option("--positions").unwrap_or("2048").parse()?,
                        option("--rows").unwrap_or("4").parse()?,
                    ))
                } else {
                    None
                };
                if args.iter().any(|a| a == "--fresh") {
                    match std::fs::remove_file(calibration::path(model)?) {
                        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
                        _ => (),
                    }
                }
                let file = if let Some((positions, rows)) = given {
                    calibration::measure_with_budget(model, positions, rows, chunk, budget)?
                } else {
                    let limit = |key: &str, default| cfg.limits[key].as_u64().unwrap_or(default);
                    let reserve =
                        limit("reserve_prompt_tokens", 2048) + limit("reserve_output_tokens", 512);
                    let rows = limit("max_active", 8) as usize;
                    calibration::measure_service(model, rows, reserve, chunk, budget)?
                };
                println!("{}", file.display());
                return Ok(());
            }
            let mut limits = cfg.limits;
            limits["intake"] = cfg.intake;
            limits["queue_timeout_s"] = cfg.queue_timeout_s;
            if simulated
                && std::env::var_os("ENGINE_FAKE_ROOT").is_some()
                && !simulated_table.is_file()
            {
                return Err("Missing simulated costs. Run: engine calibrate fake (Rust CLI: memory-aware calibrate fake)".into());
            }
            let loads = models
                .into_iter()
                .zip(shares)
                .enumerate()
                .map(|(i, (model, share))| Message::Load {
                    model,
                    budgets: Some([("unified".into(), share)].into()),
                    limits: limits.clone(),
                    victim_order: i.min(4) as u8,
                })
                .collect();
            std::panic::set_hook(Box::new(|_| eprintln!("Service error")));
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()?
                .block_on(app::serve(
                    security::KeyStore::new(&data),
                    cfg.port,
                    loads,
                    plan,
                    cfg.shutdown_grace_s,
                ))?;
        }
        "trace" => println!("{}", bench::trace_json(arg(1), seed()?)?),
        "bench" | "replay" => {
            let report = if arg(0) == "bench" {
                bench::run(arg(1), seed()?, fifo)?
            } else {
                bench::replay(&std::fs::read_to_string(arg(1))?, fifo)?
            };
            println!("{}", serde_json::to_string(&report)?)
        }
        "--help" | "-h" => println!("{usage}"),
        _ => return Err(usage.into()),
    }
    Ok(())
}

/// The checks of this machine. Each line starts with ok, warning or problem.
fn doctor(data: &std::path::Path) {
    use memory_aware::platform::Platform as _;
    let say = |outcome: &str, name: &str, found: String| println!("{outcome:8} {name}: {found}");
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    let known = matches!(os, "linux" | "macos" | "windows");
    let outcome = if known { "ok" } else { "problem" };
    say(outcome, "System", format!("{os} {arch}"));
    match std::net::TcpListener::bind(("127.0.0.1", 9000)) {
        Ok(_) => say("ok", "Port", "9000 is free".into()),
        Err(_) => say(
            "warning",
            "Port",
            "9000 is in use. Choose another with --port".into(),
        ),
    }

    let mut native = platform::Native::default();
    let begun = std::time::Instant::now();
    let mut reading = native.sample();
    // The first signal of macOS can take a moment.
    while reading.signal.is_none() && begun.elapsed().as_secs() < 5 {
        std::thread::sleep(std::time::Duration::from_millis(50));
        reading = native.sample();
    }
    let mib = |bytes: u64| bytes / memory_aware::memory::MIB;
    match (reading.available, platform::physical_bytes()) {
        (Some(free), Some(total)) => say(
            if free.saturating_mul(100) < total.saturating_mul(15) {
                "warning"
            } else {
                "ok"
            },
            "Memory",
            format!("{} of {} MiB are available", mib(free), mib(total)),
        ),
        _ => say(
            "warning",
            "Memory",
            "some memory readings are missing".into(),
        ),
    }
    // Tests write a pressure level there, as for the service.
    let simulated = std::env::var_os("ENGINE_FAKE_ROOT").and_then(|root| {
        std::fs::read_to_string(std::path::Path::new(&root).join("pressure")).ok()
    });
    let level = match simulated.as_deref().map(str::trim) {
        Some("normal") => Some("normal"),
        Some("warning") => Some("warning"),
        Some("critical") => Some("critical"),
        Some(_) => None,
        None => reading.signal.map(|(_, level)| match level {
            platform::Level::Normal => "normal",
            platform::Level::Warning => "warning",
            platform::Level::Critical => "critical",
        }),
    };
    match level {
        Some(level) => say(
            if level == "normal" { "ok" } else { "warning" },
            "Memory pressure",
            format!("the system reports {level} memory pressure"),
        ),
        None => say(
            "warning",
            "Memory pressure",
            "the system gives no signal".into(),
        ),
    }

    let file = data.join(format!(".doctor-{}", std::process::id()));
    let private = security::write_private(&file, b"").is_ok() && security::is_private(&file);
    let _ = std::fs::remove_file(&file);
    if private {
        say("ok", "Private files", "only your user can read them".into());
    } else {
        say(
            "problem",
            "Private files",
            "cannot write a file that only you can read".into(),
        );
    }
}
