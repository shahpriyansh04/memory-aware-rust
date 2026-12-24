use std::{
    collections::VecDeque,
    fs::{File, OpenOptions},
    io,
    path::{Path, PathBuf},
    process::Child,
    time::Instant,
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Normal,
    Warning,
    Critical,
}
#[derive(Clone, Copy, Default)]
pub struct Reading {
    pub footprint: Option<u64>,
    pub available: Option<u64>,
    pub signal: Option<(u64, Level)>,
}
impl Reading {
    pub fn level(self, now: u64) -> Level {
        self.signal
            .filter(|(t, _)| now.saturating_sub(*t) < 2000)
            .map(|(_, p)| p)
            .unwrap_or(Level::Warning)
    }
}
pub trait Platform {
    fn now_ms(&self) -> u64;
    fn sample(&mut self) -> Reading;
}
#[derive(Default)]
pub struct FakePlatform {
    pub now: u64,
    pub readings: VecDeque<Reading>,
}
impl Platform for FakePlatform {
    fn now_ms(&self) -> u64 {
        self.now
    }
    fn sample(&mut self) -> Reading {
        self.readings.pop_front().unwrap_or_default()
    }
}
pub fn private_file(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.write(true).create_new(true).open(path)
}
pub fn data_dir() -> Option<PathBuf> {
    if cfg!(windows) {
        return std::env::var_os("LOCALAPPDATA").map(|p| PathBuf::from(p).join("memory-aware"));
    }
    let home = PathBuf::from(std::env::var_os("HOME")?);
    Some(
        if cfg!(target_os = "macos") {
            home.join("Library/Application Support")
        } else {
            std::env::var_os("XDG_DATA_HOME")
                .map(PathBuf::from)
                .unwrap_or(home.join(".local/share"))
        }
        .join("memory-aware"),
    )
}
pub fn stop(child: &mut Child) -> io::Result<()> {
    if child.try_wait()?.is_none() {
        child.kill()?;
    }
    child.wait()?;
    Ok(())
}
pub fn footprint() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        // proc_pid_rusage writes a V0 structure for flavor 0.
        let mut buf = std::mem::MaybeUninit::<libc::rusage_info_v0>::uninit();
        unsafe {
            if libc::proc_pid_rusage(libc::getpid(), 0, buf.as_mut_ptr().cast()) == 0 {
                return Some(buf.assume_init().ri_phys_footprint);
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string("/proc/self/status").ok()?;
        Some(
            s.lines()
                .find(|x| x.starts_with("VmRSS:"))?
                .split_whitespace()
                .nth(1)?
                .parse::<u64>()
                .ok()?
                * 1024,
        )
    }
    #[cfg(not(target_os = "linux"))]
    None
}
fn available(stats: &str) -> Option<u64> {
    let page = stats
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    let count = |k: &str| {
        stats
            .lines()
            .find_map(|l| l.strip_prefix(k))?
            .trim()
            .trim_end_matches('.')
            .parse::<u64>()
            .ok()
    };
    (count("Pages free:")?.checked_sub(count("Pages speculative:")?)?
        + count("File-backed pages:")?
        + count("Pages purgeable:")?)
    .checked_mul(page)
}
pub struct Mac {
    start: Instant,
    last: Option<(u64, Level)>,
    next: u64,
}
impl Default for Mac {
    fn default() -> Self {
        Self {
            start: Instant::now(),
            last: None,
            next: 0,
        }
    }
}
fn command(cmd: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(cmd).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}
impl Platform for Mac {
    fn now_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }
    fn sample(&mut self) -> Reading {
        let now = self.now_ms();
        if now >= self.next {
            self.next = now + 500;
            if let Some(level) = command(
                "/usr/sbin/sysctl",
                &["-n", "kern.memorystatus_vm_pressure_level"],
            )
            .and_then(|s| match s.trim() {
                "1" => Some(Level::Normal),
                "2" => Some(Level::Warning),
                "4" => Some(Level::Critical),
                _ => None,
            }) {
                self.last = Some((now, level))
            }
        }
        Reading {
            footprint: footprint(),
            available: command("/usr/bin/vm_stat", &[]).and_then(|s| available(&s)),
            signal: self.last,
        }
    }
}
#[test]
fn stale_signal() {
    let mut fake = FakePlatform::default();
    fake.readings.push_back(Reading {
        signal: Some((0, Level::Normal)),
        ..Default::default()
    });
    let r = fake.sample();
    assert_eq!(r.level(1999), Level::Normal);
    assert_eq!(r.level(2000), Level::Warning);
    assert_eq!(
        available(
            "page size of 4096 bytes\nPages free: 10.\nPages speculative: 2.\nFile-backed pages: 3.\nPages purgeable: 1."
        ),
        Some(49152)
    );
}

pub fn physical_bytes() -> Option<u64> {
    if cfg!(target_os = "macos") {
        command("/usr/sbin/sysctl", &["-n", "hw.memsize"])?
            .trim()
            .parse()
            .ok()
    } else {
        None
    }
}
