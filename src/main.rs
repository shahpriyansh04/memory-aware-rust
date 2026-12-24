use memory_aware::{COMMANDS, bench, worker};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let arg = |i: usize| args.get(i).map(String::as_str).unwrap_or("");
    let seed = || match arg(2) {
        "" | "--fifo" => Ok(1),
        s => s.parse::<u64>(),
    };
    let fifo = args.iter().any(|a| a == "--fifo");
    let usage = "usage: memory-aware version | worker | trace NAME [SEED] | bench NAME [SEED] [--fifo] | replay FILE [--fifo]";
    match arg(0) {
        "version" if COMMANDS.contains(&"version") => println!("{}", env!("CARGO_PKG_VERSION")),
        "worker" => worker::run()?,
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
