//! Direct, warmed MLX step latency with fixed token IDs. No scheduler or gateway.
use memory_aware::{engine::Backend, mlx::MlxBackend};
use std::{path::Path, time::Instant};

fn main() -> Result<(), String> {
    let path = std::env::args().nth(1).ok_or("provide model directory")?;
    let mut backend = MlxBackend::load(Path::new(&path), 1 << 30)?;
    for n in 0..6 {
        backend.insert(1, 1, &[1, 2, 3, 4, 5, 6, 7, 8], 32)?;
        let mut tokens = Vec::new();
        let start = Instant::now();
        for _ in 0..40 {
            for item in backend.step(1, 256)? {
                tokens.extend(item.tokens)
            }
            if tokens.len() >= 32 {
                break;
            }
        }
        let ns = start.elapsed().as_nanos();
        assert_eq!(tokens.len(), 32);
        if n != 0 {
            println!("[{ns},{tokens:?}]");
        }
        backend.remove(1, 1)?;
    }
    Ok(())
}
