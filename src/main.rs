use memory_aware::{bench, worker};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let arg = |i: usize| args.get(i).map(String::as_str).unwrap_or("");
    let seed = || {
        if arg(2).is_empty() || arg(2) == "--fifo" {
            Ok(1)
        } else {
            arg(2).parse::<u64>()
        }
    };
    let fifo = args.iter().any(|a| a == "--fifo");
    match arg(0){
 "version"=>println!("{}",env!("CARGO_PKG_VERSION")),
 "worker"=>worker::run()?,
 "trace"=>println!("{}",bench::trace_json(arg(1),seed()?)?),
 "bench"=>println!("{}",serde_json::to_string(&bench::run(arg(1),seed()?,fifo)?)?),
 "replay"=>println!("{}",serde_json::to_string(&bench::replay(&std::fs::read_to_string(arg(1))?,fifo)?)?),
 _=>return Err("usage: memory-aware version | worker | trace NAME [SEED] | bench NAME [SEED] [--fifo] | replay FILE [--fifo]".into())
 }
    Ok(())
}
