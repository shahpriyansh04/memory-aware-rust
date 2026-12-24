//! Per-pool budget selection and model checks before the engine accepts requests.
use crate::{engine::Backend, memory::MIB, mlx::MlxBackend, protocol::Model};
use std::{collections::BTreeMap, fs, io, path::Path};

pub type Budgets = BTreeMap<String, u64>;

#[derive(Clone, Copy, Debug)]
pub enum Kind {
    Unified,
    Device,
    Host,
}

#[derive(Clone, Copy, Debug)]
pub struct Capacity<'a> {
    pub id: &'a str,
    pub kind: Kind,
    pub total: u64,
    pub used_by_others: u64,
}

impl Capacity<'_> {
    fn percent(&self, n: u64) -> u64 {
        (self.total / 100) * n + (self.total % 100) * n / 100
    }
    pub fn allowed(&self) -> (u64, u64) {
        let max = self.percent(if matches!(self.kind, Kind::Device) {
            95
        } else {
            75
        });
        (1024 * MIB, max / MIB * MIB)
    }
    pub fn automatic(&self) -> u64 {
        self.automatic_for(false)
    }
    fn automatic_for(&self, beside_gpu: bool) -> u64 {
        (match self.kind {
            Kind::Unified => self.percent(50),
            Kind::Device => self.percent(80).saturating_sub(self.used_by_others),
            Kind::Host => self.percent(if beside_gpu { 25 } else { 50 }),
        }) / MIB
            * MIB
    }
}

fn grouped(value: u64) -> String {
    let digits = value.to_string();
    let mut output = String::new();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            output.push(',');
        }
        output.push(ch);
    }
    output
}

/// Convert a user setting expressed in MiB to validated byte budgets.
pub fn from_setting(
    pools: &[Capacity<'_>],
    setting: &serde_json::Value,
) -> Result<Budgets, String> {
    if setting == "auto" {
        return choose_budgets(pools, None);
    }
    let bytes = |v: &serde_json::Value| {
        v.as_u64()
            .and_then(|n| n.checked_mul(MIB))
            .ok_or("Expected a whole number of MiB.")
    };
    let mut requested = Budgets::new();
    if let Some(table) = setting.as_object() {
        for (id, value) in table {
            requested.insert(id.clone(), bytes(value)?);
        }
    } else {
        let devices: Vec<_> = pools
            .iter()
            .copied()
            .filter(|p| matches!(p.kind, Kind::Device))
            .collect();
        let targets = if devices.is_empty() { pools } else { &devices };
        let [main] = targets else {
            return Err("Specify one budget per memory pool.".into());
        };
        requested.insert(main.id.to_owned(), bytes(setting)?);
    }
    choose_budgets(pools, Some(&requested))
}

/// Omitted pools receive their automatic allocation. An explicit empty assignment
/// means this model was given no share and must never be expanded to the default.
pub fn choose_budgets(pools: &[Capacity<'_>], wanted: Option<&Budgets>) -> Result<Budgets, String> {
    if pools.is_empty() || wanted.is_some_and(Budgets::is_empty) {
        return Err("No memory was assigned to this model.".into());
    }
    if let Some(id) = wanted
        .into_iter()
        .flat_map(Budgets::keys)
        .find(|id| !pools.iter().any(|pool| pool.id == *id))
    {
        let names = pools.iter().map(|p| p.id).collect::<Vec<_>>().join(", ");
        return Err(format!(
            "There is no memory pool {id:?}. This machine has: {names}."
        ));
    }
    let beside_gpu = pools.iter().any(|p| matches!(p.kind, Kind::Device));
    let mut result = Budgets::new();
    for pool in pools {
        let (min, max) = pool.allowed();
        if max < min {
            return Err(format!(
                "Pool {} cannot support a 1,024 MiB minimum budget.",
                pool.id
            ));
        }
        let value = wanted
            .and_then(|w| w.get(pool.id))
            .copied()
            .unwrap_or_else(|| pool.automatic_for(beside_gpu));
        if value == 0 || !(min..=max).contains(&value) {
            return Err(format!(
                "The budget for {} must be between {} and {} MiB.",
                pool.id,
                grouped(min.div_ceil(MIB)),
                grouped(max / MIB)
            ));
        }
        if result.insert(pool.id.to_owned(), value).is_some() {
            return Err(format!("Duplicate memory pool {:?}.", pool.id));
        }
    }
    Ok(result)
}

#[cfg(target_os = "linux")]
fn linux_capacity() -> Option<u64> {
    let info = fs::read_to_string("/proc/meminfo").ok()?;
    let mut total = info
        .lines()
        .find_map(|l| l.strip_prefix("MemTotal:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)?;
    for file in [
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ] {
        if let Some(limit) = fs::read_to_string(file)
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
        {
            total = total.min(limit);
        }
    }
    Some(total)
}

/// The fake backend models a fixed 24 GiB machine on every CI host.
pub fn unified(fake: bool, wanted: Option<&Budgets>) -> Result<u64, String> {
    let total = if fake {
        24_576 * MIB
    } else {
        #[cfg(target_os = "linux")]
        let capacity = linux_capacity();
        #[cfg(not(target_os = "linux"))]
        let capacity = crate::platform::physical_bytes();
        capacity.ok_or("Physical memory capacity unavailable.")?
    };
    let pool = Capacity {
        id: "unified",
        kind: Kind::Unified,
        total,
        used_by_others: 0,
    };
    Ok(choose_budgets(&[pool], wanted)?["unified"])
}

/// Metadata only. An unreadable shard invalidates the total instead of reducing it.
pub fn weight_bytes(path: &Path) -> io::Result<u64> {
    if path.is_file() {
        return Ok(fs::metadata(path)?.len());
    }
    let mut bytes = 0u64;
    for entry in path.read_dir()? {
        let file = entry?.path();
        if matches!(
            file.extension().and_then(|s| s.to_str()),
            Some("safetensors" | "gguf")
        ) {
            let meta = file.metadata()?;
            if meta.is_file() {
                bytes = bytes
                    .checked_add(meta.len())
                    .ok_or_else(|| io::Error::other("weight size overflow"))?;
            }
        }
    }
    Ok(bytes)
}

pub fn safety_margin(budget: u64) -> u64 {
    budget.div_ceil(10 * MIB).max(384) * MIB
}

pub fn check_load_peak(model: &Model, budget: u64) -> Result<(), String> {
    let weights = weight_bytes(Path::new(&model.path)).unwrap_or(0);
    if weights == 0 {
        return Err(format!("The files of '{}' are missing.", model.alias));
    }
    check_weights(model, weights, budget)
}
pub fn check_weights(model: &Model, weights: u64, budget: u64) -> Result<(), String> {
    let needed = u128::from(weights) + u128::from(safety_margin(budget));
    if needed > u128::from(budget) {
        return Err(format!(
            "Loading '{}' needs about {} MiB. The budget is {} MiB. Choose a smaller model or a larger budget.",
            model.alias,
            grouped(needed.div_ceil(u128::from(MIB)) as u64),
            grouped(budget / MIB)
        ));
    }
    Ok(())
}

/// Reserve group 0 for startup. The policy starts numbering at 1.
pub fn warm_up(device: &mut MlxBackend, chunk: u64) -> Result<(), String> {
    let mut prompt = device.render(&[("user".into(), "Hello".into())])?;
    prompt.truncate(64);
    device.insert(0, 0, &prompt, 4)?;
    // Leave room for MLX's transition between prompt consumption and decoding.
    for _ in 0..prompt.len() + 8 {
        if device.step(0, chunk)?.iter().any(|a| a.finish.is_some()) {
            device.remove(0, 0)?;
            return device.release_unused();
        }
    }
    Err("MLX warm-up failed to complete.".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    const RAM: Capacity = Capacity {
        id: "unified",
        kind: Kind::Unified,
        total: 16384 * MIB,
        used_by_others: 0,
    };
    const GPU: Capacity = Capacity {
        id: "gpu:0",
        kind: Kind::Device,
        total: 12000 * MIB,
        used_by_others: 1000 * MIB,
    };
    const HOST: Capacity = Capacity {
        id: "host",
        kind: Kind::Host,
        total: 32768 * MIB,
        used_by_others: 100 * MIB,
    };
    #[test]
    fn automatic_allocations() {
        assert_eq!(unified(true, None), Ok(12288 * MIB));
        assert_eq!(HOST.automatic(), 16384 * MIB);
        assert_eq!(GPU.automatic(), 8600 * MIB);
        for low in [
            Capacity {
                total: 1600 * MIB,
                ..RAM
            },
            Capacity {
                total: 1000 * MIB,
                ..RAM
            },
            Capacity {
                used_by_others: u64::MAX,
                ..GPU
            },
        ] {
            assert!(choose_budgets(&[low], None).is_err());
        }
        assert_eq!(
            Capacity {
                total: u64::MAX,
                ..RAM
            }
            .automatic(),
            u64::MAX / 2 / MIB * MIB
        );
        let budget = from_setting(&[HOST, GPU], &serde_json::json!(2048)).unwrap();
        assert_eq!(budget["gpu:0"], 2048 * MIB);
        assert_eq!(budget["host"], 8192 * MIB);
    }
    #[test]
    fn explicit_assignments() {
        let selected = [("gpu:0".into(), 2048 * MIB)].into();
        let result = choose_budgets(&[HOST, GPU], Some(&selected)).unwrap();
        assert_eq!(result["host"], 8192 * MIB);
        assert_eq!(result["gpu:0"], 2048 * MIB);
        assert!(
            unified(true, Some(&selected))
                .unwrap_err()
                .contains("This machine has: unified")
        );
        assert!(unified(true, Some(&Budgets::new())).is_err());
        for n in [1023, 1024, 18432, 18433] {
            let b = unified(true, Some(&[("unified".into(), n * MIB)].into()));
            if (1024..=18432).contains(&n) {
                assert_eq!(b.unwrap(), n * MIB);
            } else {
                assert!(b.unwrap_err().contains("between 1,024 and 18,432 MiB"));
            }
        }
    }
    #[test]
    fn preflight_counts_only_weights_and_rounds_up() {
        let root = std::env::temp_dir().join(format!(
            "memory-budget-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let model = Model {
            alias: "fixture".into(),
            backend: "mlx".into(),
            path: root.to_string_lossy().into_owned(),
            revision: "1".into(),
        };
        fs::write(root.join("config.json"), b"{}").unwrap();
        assert!(
            check_load_peak(&model, 1024 * MIB)
                .unwrap_err()
                .contains("missing")
        );
        fs::File::create(root.join("model.safetensors"))
            .unwrap()
            .set_len(640 * MIB)
            .unwrap();
        check_load_peak(&model, 1024 * MIB).unwrap();
        fs::write(root.join("extra.gguf"), [1]).unwrap();
        assert!(
            check_load_peak(&model, 1024 * MIB)
                .unwrap_err()
                .contains("needs about 1,025 MiB")
        );
        assert_eq!(safety_margin(4000 * MIB + 1), 401 * MIB);
        fs::remove_dir_all(&root).unwrap();
    }
}
