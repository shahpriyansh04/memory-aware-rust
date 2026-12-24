use memory_aware::{
    COMMANDS, bench, calibration,
    gateway::Service,
    protocol::{Message, Model},
    worker,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let arg = |i: usize| args.get(i).map(String::as_str).unwrap_or("");
    let seed = || match arg(2) {
        "" | "--fifo" => Ok(1),
        s => s.parse::<u64>(),
    };
    let fifo = args.iter().any(|a| a == "--fifo");
    let usage = "usage: memory-aware calibrate PATH ALIAS REVISION POSITIONS ROWS | serve PATH ALIAS REVISION [PORT] | serve fake [PORT] | version | worker | trace NAME [SEED] | bench NAME [SEED] [--fifo] | replay FILE [--fifo]";
    match arg(0) {
        "version" if COMMANDS.contains(&"version") => println!("{}", env!("CARGO_PKG_VERSION")),
        "worker" => worker::run()?,
        "calibrate" | "serve" => {
            use std::sync::{
                Arc,
                atomic::{AtomicBool, Ordering},
            };
            let fake = arg(1) == "fake" && arg(0) == "serve";
            if !fake && arg(3).is_empty() {
                return Err(usage.into());
            }
            let model = Model {
                alias: if fake { "fake" } else { arg(2) }.into(),
                path: arg(1).into(),
                backend: if fake { "fake" } else { "mlx" }.into(),
                revision: if fake { "0" } else { arg(3) }.into(),
            };
            if arg(0) == "calibrate" {
                let file = calibration::measure(&model, arg(4).parse()?, arg(5).parse()?, 256)?;
                println!("{}", file.display());
                return Ok(());
            }
            let port = args
                .get(if fake { 2 } else { 4 })
                .map(|s| s.parse::<u16>())
                .transpose()?
                .unwrap_or(9000);
            let done = Arc::new(AtomicBool::new(false));
            let flag = done.clone();
            ctrlc::set_handler(move || flag.store(true, Ordering::Release))?;
            let load = Message::Load {
                model,
                budgets: None,
                limits: Default::default(),
                victim_order: 0,
            };
            let mut service = Service::start(std::env::current_exe()?, load, port)?;
            eprintln!(
                "Health probes listening on http://127.0.0.1:{}",
                service.port()
            );
            while !done.load(Ordering::Acquire) {
                service.next_event()?;
            }
            service.stop(5.)?;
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
