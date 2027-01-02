//! Cache accounting. Sizes are bytes unless explicitly named positions or cells.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
pub const MIB: u64 = 1024 * 1024;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Pool {
    pub baseline: u64,
    pub used: u64,
    pub live: u64,
    pub budget: u64,
}
impl Pool {
    /// Memory in use once the reserved cache is full, without anything temporary.
    pub fn base(self, cache: u64) -> u64 {
        self.baseline
            .saturating_add(cache)
            .max(self.used.saturating_add(cache.saturating_sub(self.live)))
    }
    pub fn peak(self, cache: u64, temp: u64) -> u64 {
        let margin = self.budget.div_ceil(10 * MIB).max(384) * MIB;
        self.base(cache).saturating_add(temp).saturating_add(margin)
    }
    pub fn minimum(self, cache: u64, temp: u64) -> u64 {
        let mib = self
            .baseline
            .saturating_add(cache)
            .saturating_add(temp)
            .div_ceil(MIB);
        (mib + 384).max((10 * mib).div_ceil(9)).saturating_mul(MIB)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub block: u64,
    pub cells: bool,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Charge {
    pub positions: u64,
    pub wasted: u64,
}
impl Layout {
    pub fn price(self, rows: impl IntoIterator<Item = u64>) -> Charge {
        let mut width = 0;
        let mut sum = 0u64;
        let mut count = 0;
        for row in rows {
            let capacity = row
                .div_ceil(self.block.max(1))
                .saturating_mul(self.block.max(1));
            width = width.max(capacity);
            sum = sum.saturating_add(capacity);
            count += 1;
        }
        let positions = if self.cells {
            sum
        } else {
            width.saturating_mul(count)
        };
        Charge {
            positions,
            wasted: positions - sum,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Prefill,
    Decode,
    Join,
    Remove,
    Transition,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Shape {
    pub kind: Kind,
    pub rows: usize,
    pub chunk: u64,
    pub positions: u64,
}
impl Shape {
    fn covers(self, other: Shape) -> bool {
        self.kind == other.kind
            && self.rows >= other.rows
            && self.chunk >= other.chunk
            && self.positions >= other.positions
    }
}
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Calibration(pub Vec<(Shape, u64)>);
impl Calibration {
    pub fn transient(&self, shape: Shape) -> Option<u64> {
        let &(_, bytes) = self
            .0
            .iter()
            .filter(|(s, _)| s.covers(shape))
            .min_by_key(|(s, _)| {
                (
                    s.rows as u128 * s.positions as u128,
                    s.chunk,
                    s.rows,
                    s.positions,
                )
            })?;
        let mib = (bytes as u128 * 6).div_ceil((5 * MIB) as u128);
        Some((mib as u64).max(256).saturating_mul(MIB))
    }
    /// Compare a finished operation with its price. After a low estimate, this size and every
    /// larger one cost at least what was measured. `base` is the memory it was approved with,
    /// `active` the higher of the bytes in use before and after it.
    pub fn learn(&mut self, shape: Shape, base: u64, active: u64, peak: u64) -> Option<Learned> {
        let price = self.transient(shape)?;
        let predicted = base.saturating_add(price);
        // Memory that was in use anyway is not temporary.
        let temporary = peak.saturating_sub(base.min(active));
        let corrected = peak > predicted || temporary > price;
        if corrected {
            for (covering, estimate) in &mut self.0 {
                if covering.covers(shape) {
                    *estimate = (*estimate).max(temporary)
                }
            }
        }
        Some(Learned {
            predicted,
            measured: peak,
            temporary,
            corrected,
        })
    }
}
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub struct Learned {
    pub predicted: u64,
    pub measured: u64,
    pub temporary: u64,
    pub corrected: bool,
}

/// The device owner holds this ledger across async cleanup. Tokens cannot be
/// confused after ID reuse, even across different ledger instances.
#[derive(Clone, Debug)]
pub struct Reservation {
    id: u64,
    token: std::sync::Arc<()>,
}
#[derive(Default, Debug)]
pub struct Ledger {
    held: BTreeMap<u64, (Reservation, u64, u64, bool)>,
}
impl Ledger {
    pub fn reserve(&mut self, group: u64, id: u64, positions: u64) -> Option<Reservation> {
        if self.held.contains_key(&id) {
            return None;
        }
        let row = Reservation {
            id,
            token: std::sync::Arc::new(()),
        };
        self.held.insert(id, (row.clone(), group, positions, false));
        Some(row)
    }
    pub fn begin_release(&mut self, row: &Reservation) -> bool {
        if let Some((current, _, _, releasing)) = self.held.get_mut(&row.id)
            && std::sync::Arc::ptr_eq(&current.token, &row.token)
            && !*releasing
        {
            *releasing = true;
            return true;
        }
        false
    }
    pub fn finish_release(&mut self, row: &Reservation) -> bool {
        if self
            .held
            .get(&row.id)
            .is_some_and(|(current, _, _, releasing)| {
                *releasing && std::sync::Arc::ptr_eq(&current.token, &row.token)
            })
        {
            self.held.remove(&row.id);
            true
        } else {
            false
        }
    }
    pub fn reserved(&self, layout: Layout) -> u64 {
        let mut groups = BTreeMap::<u64, Vec<u64>>::new();
        for (_, group, size, _) in self.held.values() {
            groups.entry(*group).or_default().push(*size)
        }
        groups
            .into_values()
            .fold(0u64, |n, g| n.saturating_add(layout.price(g).positions))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prd_worked_example() {
        let layout = Layout {
            block: 256,
            cells: false,
        };
        let bytes = |rows: &[u64]| layout.price(rows.iter().copied()).positions * 28672;
        let one = bytes(&[8448, 768, 768, 768]);
        let two = bytes(&[8448]) + bytes(&[768; 3]);
        assert_eq!((one, two), (924 * MIB, 294 * MIB));
        let pool = Pool {
            budget: 3072 * MIB,
            baseline: 1792 * MIB,
            used: 1792 * MIB,
            live: 0,
        };
        assert_eq!(pool.peak(one, 384 * MIB), 3484 * MIB);
        assert_eq!(pool.peak(two, 384 * MIB), 2854 * MIB);
        assert_eq!(pool.minimum(two, 384 * MIB), 2854 * MIB);
        assert_eq!(
            Layout {
                block: 1,
                cells: true
            }
            .price([2, 8]),
            Charge {
                positions: 10,
                wasted: 0
            }
        );
    }
    #[test]
    fn calibration_raises_covering_shapes_and_refuses_missing_shapes() {
        let shape = Shape {
            kind: Kind::Decode,
            chunk: 256,
            rows: 2,
            positions: 500,
        };
        let wide = Shape {
            positions: 900,
            ..shape
        };
        let mut t = Calibration(vec![(wide, 300 * MIB), (shape, 100 * MIB)]);
        assert_eq!(t.transient(shape), Some(256 * MIB));
        assert_eq!(t.transient(wide), Some(360 * MIB));
        let seen = t.learn(shape, 100 * MIB, 100 * MIB, 500 * MIB).unwrap();
        assert!(seen.corrected && seen.temporary == 400 * MIB);
        assert!(
            !t.learn(shape, 100 * MIB, 100 * MIB, 500 * MIB)
                .unwrap()
                .corrected
        );
        assert_eq!(t.transient(wide), Some(480 * MIB));
        assert_eq!(t.transient(Shape { rows: 3, ..shape }), None);
    }
    #[test]
    fn shuffled_cleanup_charges_until_confirmation() {
        let mut seed = 42u64;
        let layout = Layout {
            block: 256,
            cells: false,
        };
        let mut ledger = Ledger::default();
        for _ in 0..100 {
            let mut rows: Vec<_> = (0..12)
                .map(|i| ledger.reserve(i % 3, i, i * 128 + 1).unwrap())
                .collect();
            while !rows.is_empty() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let r = rows.swap_remove(seed as usize % rows.len());
                let before = ledger.reserved(layout);
                assert!(!ledger.finish_release(&r));
                assert!(ledger.begin_release(&r));
                assert!(!ledger.begin_release(&r));
                assert_eq!(ledger.reserved(layout), before);
                assert!(ledger.finish_release(&r));
                assert!(!ledger.finish_release(&r));
            }
            assert_eq!(ledger.reserved(layout), 0);
        }
    }
}
