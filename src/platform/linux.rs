use super::Level;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::{Duration, Instant},
};

fn field(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let mut it = l.split_whitespace();
        (it.next()? == key).then(|| it.next()?.parse().ok())?
    })
}
fn kib(text: &str, key: &str) -> Option<u64> {
    field(text, key)?.checked_mul(1024)
}

#[derive(Default)]
struct Groups {
    dirs: Vec<PathBuf>,
    old: bool,
}
fn resolve(mounts: &str, groups: &str) -> Groups {
    for old in [true, false] {
        for g in groups.lines() {
            let mut parts = g.splitn(3, ':');
            parts.next();
            let Some(ctrl) = parts.next() else { continue };
            if !(if old {
                ctrl.split(',').any(|c| c == "memory")
            } else {
                ctrl.is_empty()
            }) {
                continue;
            }
            let Some(member) = parts.next() else { continue };
            for m in mounts.lines() {
                let Some((a, b)) = m.split_once(" - ") else {
                    continue;
                };
                if !(if old {
                    b.starts_with("cgroup ")
                        && b.split_whitespace()
                            .last()
                            .unwrap_or("")
                            .split(',')
                            .any(|c| c == "memory")
                } else {
                    b.starts_with("cgroup2 ")
                }) {
                    continue;
                }
                let mut cols = a.split_whitespace().skip(3);
                let (Some(root), Some(dir)) = (cols.next(), cols.next()) else {
                    continue;
                };
                let base = PathBuf::from(dir.replace("\\040", " "));
                let rel = Path::new(member)
                    .strip_prefix(root)
                    .or_else(|_| Path::new(member).strip_prefix("/"))
                    .unwrap_or(Path::new(""));
                let mut path = base.clone();
                if rel
                    .components()
                    .all(|c| matches!(c, std::path::Component::Normal(_)))
                {
                    path.push(rel)
                }
                let dirs = path
                    .ancestors()
                    .take_while(|p| p.starts_with(&base))
                    .map(Path::to_owned)
                    .collect();
                return Groups { dirs, old };
            }
        }
    }
    Groups::default()
}
fn groups() -> &'static Groups {
    static GROUPS: OnceLock<Groups> = OnceLock::new();
    GROUPS.get_or_init(|| {
        resolve(
            &fs::read_to_string("/proc/self/mountinfo").unwrap_or_default(),
            &fs::read_to_string("/proc/self/cgroup").unwrap_or_default(),
        )
    })
}
fn memory(group: &Groups, mem: &str) -> Option<(u64, Option<u64>)> {
    let machine = kib(mem, "MemTotal:")?;
    let mut total = machine;
    let mut free = kib(mem, "MemAvailable:");
    for dir in &group.dirs {
        let number = |key: &str| {
            fs::read_to_string(dir.join(key))
                .ok()?
                .trim()
                .parse::<u64>()
                .ok()
        };
        let stat = fs::read_to_string(dir.join("memory.stat")).unwrap_or_default();
        let (hard, soft, usage, names) = if group.old {
            (
                number("memory.limit_in_bytes"),
                field(&stat, "hierarchical_memory_limit"),
                "memory.usage_in_bytes",
                [
                    "total_active_file",
                    "total_inactive_file",
                    "total_mapped_file",
                ],
            )
        } else {
            (
                number("memory.max"),
                number("memory.high"),
                "memory.current",
                ["active_file", "inactive_file", "file_mapped"],
            )
        };
        let Some(limit) = [hard, soft]
            .into_iter()
            .flatten()
            .filter(|&x| x > 0 && x < machine)
            .min()
        else {
            continue;
        };
        total = total.min(limit);
        let reclaim = match names.map(|k| field(&stat, k)) {
            [Some(a), Some(b), Some(c)] => a.saturating_add(b).saturating_sub(c),
            _ => 0,
        };
        free = free
            .zip(number(usage))
            .map(|(a, u)| a.min(limit.saturating_sub(u.saturating_sub(reclaim))));
    }
    Some((total, free.map(|x| x.min(total))))
}
fn read() -> Option<(u64, Option<u64>)> {
    memory(groups(), &fs::read_to_string("/proc/meminfo").ok()?)
}
pub fn total() -> Option<u64> {
    Some(read()?.0)
}
pub fn available() -> Option<u64> {
    read()?.1
}
pub fn footprint(pid: u32) -> Option<u64> {
    static SHARES: Mutex<BTreeMap<u32, (Instant, u64)>> = Mutex::new(BTreeMap::new());
    let mut shares = SHARES.lock().ok()?;
    let now = Instant::now();
    if shares.get(&pid).is_none_or(|(next, _)| *next <= now) {
        let s = fs::read_to_string(format!("/proc/{pid}/smaps_rollup")).unwrap_or_default();
        let share = kib(&s, "Rss:")
            .zip(kib(&s, "Pss:"))
            .map_or(0, |(a, b)| a.saturating_sub(b));
        let next = now + Duration::from_secs(10).max(now.elapsed() * 100);
        shares.insert(pid, (next, share));
    }
    let s = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    Some(
        kib(&s, "VmRSS:")?
            .saturating_sub(shares[&pid].1)
            .max(kib(&s, "RssAnon:").unwrap_or(1)),
    )
}
fn stalls(path: &Path) -> Option<(u64, u64)> {
    let s = fs::read_to_string(path).ok()?;
    let read = |prefix: &str| {
        s.lines()
            .find(|l| l.starts_with(prefix))?
            .split_once("total=")?
            .1
            .trim()
            .parse()
            .ok()
    };
    Some((read("some ")?, read("full ")?))
}
fn level(some: f64, full: f64, prev: f64) -> Level {
    if full.min(prev) >= 0.3 {
        Level::Critical
    } else if some >= 0.1 || full >= 0.3 {
        Level::Warning
    } else {
        Level::Normal
    }
}
thread_local! {static LAST:std::cell::Cell<Option<(Instant,u64,u64,f64)>>=const{std::cell::Cell::new(None)};}
fn read_stalls() -> Option<(u64, u64)> {
    groups()
        .dirs
        .first()
        .and_then(|d| stalls(&d.join("memory.pressure")))
        .or_else(|| stalls(Path::new("/proc/pressure/memory")))
}
pub fn estimated() -> bool {
    read_stalls().is_none()
}
pub fn pressure() -> Option<Level> {
    let Some((some, full)) = read_stalls() else {
        let (total, free) = read()?;
        let percent = free?.saturating_mul(100).checked_div(total)?;
        return Some(if percent < 8 {
            Level::Critical
        } else if percent < 15 {
            Level::Warning
        } else {
            Level::Normal
        });
    };
    LAST.with(|last| {
        let now = Instant::now();
        let (start, a, b, prev) = last.get().unwrap_or((now, some, full, 0.));
        let len = (now - start).as_micros().max(500000) as f64;
        let share = full.saturating_sub(b) as f64 / len;
        last.set(Some((now, some, full, share)));
        Some(level(some.saturating_sub(a) as f64 / len, share, prev))
    })
}
#[test]
fn hierarchy() {
    let g = resolve(
        "1 1 1 /team /sys/fs/cgroup ro - cgroup2 cgroup rw",
        "0::/team/job",
    );
    assert_eq!(
        g.dirs,
        [
            PathBuf::from("/sys/fs/cgroup/job"),
            PathBuf::from("/sys/fs/cgroup")
        ]
    );
    assert_eq!(level(0.5, 0.3, 0.), Level::Warning);
    assert_eq!(level(0.5, 0.3, 0.3), Level::Critical);
    assert!(available().unwrap() <= total().unwrap());
    assert!(footprint(std::process::id()).unwrap() > 0);
}

#[test]
fn ancestor_limits_and_cache() {
    let dir = std::env::temp_dir().join(format!("native-memory-{}", std::process::id()));
    let child = dir.join("job");
    fs::create_dir_all(&child).unwrap();
    let mem = "MemTotal: 4096 kB\nMemAvailable: 2048 kB";
    let g = Groups {
        dirs: vec![child.clone(), dir.clone()],
        old: false,
    };
    fs::write(dir.join("memory.high"), "1000000").unwrap();
    fs::write(dir.join("memory.max"), "max").unwrap();
    fs::write(dir.join("memory.current"), "900000").unwrap();
    fs::write(
        dir.join("memory.stat"),
        "active_file 40000\ninactive_file 60000\nfile_mapped 30000",
    )
    .unwrap();
    fs::write(child.join("memory.max"), "800000").unwrap();
    assert_eq!(memory(&g, mem), Some((800000, None)));
    fs::write(child.join("memory.current"), "200000").unwrap();
    assert_eq!(memory(&g, mem), Some((800000, Some(170000))));
    let g = Groups {
        dirs: vec![dir.clone()],
        old: true,
    };
    fs::write(dir.join("memory.stat"), "hierarchical_memory_limit 500000").unwrap();
    fs::write(dir.join("memory.usage_in_bytes"), "450000").unwrap();
    assert_eq!(memory(&g, mem), Some((500000, Some(50000))));
    fs::remove_dir_all(dir).unwrap();
}
