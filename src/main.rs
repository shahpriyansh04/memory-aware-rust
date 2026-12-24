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
    let usage = "usage: memory-aware catalog | list | pull ALIAS | remove ALIAS | key | doctor | calibrate ALIAS | serve ALIAS [--port PORT] [--budget MiB] [--config FILE] | version | worker | trace NAME [SEED] | bench NAME [SEED] [--fifo] | replay FILE [--fifo]";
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
                    .position(|a| a == name)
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
                println!(
                    "{} {} | process footprint {:?} bytes | RAM {:?} bytes",
                    std::env::consts::OS,
                    std::env::consts::ARCH,
                    platform::footprint(),
                    platform::physical_bytes()
                );
                println!(
                    "Loopback port 9000 available: {}",
                    std::net::TcpListener::bind(("127.0.0.1", 9000)).is_ok()
                );
                println!(
                    "Keys readable: {}",
                    security::KeyStore::new(&data)
                        .authenticate("diagnostic")
                        .is_ok()
                );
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
            let model = if explicit {
                if arg(3).is_empty() {
                    return Err(usage.into());
                }
                Model {
                    alias: alias.into(),
                    path: std::path::absolute(arg(1))?.to_string_lossy().into_owned(),
                    revision: arg(3).into(),
                    backend: backend
                        .unwrap_or(if gguf { "llamacpp" } else { "mlx" })
                        .into(),
                }
            } else if cfg.model == "fake" {
                Model {
                    alias: "fake".into(),
                    path: "fake".into(),
                    backend: "fake".into(),
                    revision: "0".into(),
                }
            } else {
                catalog::resolve(&root, &cfg.model, backend.unwrap_or(default_backend))?
            };
            let chosen = match cfg.budget {
                serde_json::Value::String(s) if s == "auto" => None,
                serde_json::Value::Number(n) => Some(n.as_u64().ok_or("Invalid budget")?),
                serde_json::Value::Object(map) if map.len() == 1 => Some(
                    map.get("unified")
                        .and_then(|v| v.as_u64())
                        .ok_or("Expected unified pool")?,
                ),
                _ => return Err("Invalid memory budget".into()),
            };
            let budgets = chosen
                .map(|n| {
                    n.checked_mul(1 << 20)
                        .map(|b| [("unified".to_owned(), b)].into())
                        .ok_or("Invalid memory budget")
                })
                .transpose()?;
            let budget = memory_aware::budgets::unified(model.backend == "fake", budgets.as_ref())?;
            if model.backend == "fake" {
                memory_aware::budgets::check_weights(
                    &model,
                    1024 * memory_aware::memory::MIB,
                    budget,
                )?;
            }
            if arg(0) == "calibrate" {
                if model.backend == "fake" {
                    println!("Fake backend uses fixed costs");
                    return Ok(());
                }
                let (positions, rows) = if explicit {
                    (arg(4).parse()?, arg(5).parse()?)
                } else {
                    (
                        option("--positions").unwrap_or("2048").parse()?,
                        option("--rows").unwrap_or("4").parse()?,
                    )
                };
                println!(
                    "{}",
                    calibration::measure_with_budget(
                        &model,
                        positions,
                        rows,
                        cfg.limits["chunk_tokens"].as_u64().unwrap_or(256),
                        budget
                    )?
                    .display()
                );
                return Ok(());
            }
            let mut limits = cfg.limits;
            limits["intake"] = cfg.intake;
            limits["queue_timeout_s"] = cfg.queue_timeout_s;
            let load = Message::Load {
                model,
                budgets,
                limits,
                victim_order: 0,
            };
            std::panic::set_hook(Box::new(|_| eprintln!("Service error")));
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()?
                .block_on(app::serve(
                    security::KeyStore::new(&data),
                    cfg.port,
                    load,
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
