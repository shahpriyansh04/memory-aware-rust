//! One elapsed sample, JSON-compatible [elapsed ns, sum of reserved bytes].
use memory_aware::memory::Layout;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let layouts = [
        Layout {
            block: 256,
            cells: false,
        },
        Layout {
            block: 1,
            cells: true,
        },
    ];
    let groups: Vec<Vec<(u64, u64)>> = (0..256)
        .map(|i| {
            (0..=i % 8)
                .map(|j| (1 + (i * 97 + j * 31) % 8192, 256))
                .collect()
        })
        .collect();
    let run = |rounds| {
        let mut sum = 0;
        for _ in 0..rounds {
            for layout in black_box(&layouts) {
                for rows in black_box(&groups) {
                    sum += layout.price(rows.iter().map(|(p, r)| p + r)).positions * 28672;
                }
            }
        }
        black_box(sum)
    };
    run(20);
    let start = Instant::now();
    let sum = run(1000);
    println!("[{}, {sum}]", start.elapsed().as_nanos());
}
