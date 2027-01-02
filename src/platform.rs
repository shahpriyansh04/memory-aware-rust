use std::{
    collections::VecDeque,
    fs::File,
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
    #[cfg(windows)]
    return windows::private(path, "new");
    #[cfg(not(windows))]
    {
        let mut opts = std::fs::OpenOptions::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        opts.write(true).create_new(true).open(path)
    }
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
/// Ask a process to stop, then force it after `grace_s` seconds. One that is gone is fine.
/// Windows has no such question for a program without a window, so there it is forced at once.
pub fn stop_process(pid: u32, grace_s: f64) -> io::Result<()> {
    #[cfg(unix)]
    {
        let pid = libc::pid_t::try_from(pid)
            .ok()
            .filter(|&pid| pid > 1)
            .ok_or(io::ErrorKind::InvalidInput)?;
        // SAFETY: kill takes two numbers. A positive one names a single process.
        let send = |signal| match unsafe { libc::kill(pid, signal) } {
            0 => Ok(true),
            _ => match io::Error::last_os_error() {
                e if e.raw_os_error() == Some(libc::ESRCH) => Ok(false),
                e => Err(e),
            },
        };
        let end = Instant::now() + std::time::Duration::from_secs_f64(grace_s.clamp(0., 3600.));
        if !send(libc::SIGTERM)? {
            return Ok(());
        }
        while Instant::now() < end {
            if !send(0)? {
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        send(libc::SIGKILL).map(|_| ())
    }
    #[cfg(windows)]
    {
        let _ = grace_s;
        windows::end(pid)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (pid, grace_s);
        Err(io::ErrorKind::Unsupported.into())
    }
}
pub fn footprint() -> Option<u64> {
    footprint_of(std::process::id())
}
/// What one process of this user holds in memory.
pub fn footprint_of(pid: u32) -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        // proc_pid_rusage writes a V0 structure for flavor 0.
        let mut buf = std::mem::MaybeUninit::<libc::rusage_info_v0>::uninit();
        unsafe {
            if libc::proc_pid_rusage(pid as libc::pid_t, 0, buf.as_mut_ptr().cast()) == 0 {
                return Some(buf.assume_init().ri_phys_footprint);
            }
        }
    }
    #[cfg(any(target_os = "linux", windows))]
    {
        sensors::footprint(pid)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = pid;
        None
    }
}
use std::{
    sync::{Arc, Mutex, mpsc},
    thread,
};

#[cfg(any(target_os = "macos", test))]
fn capacity(free: u64, speculative: u64, file: u64, purgeable: u64, page: u64) -> Option<u64> {
    free.checked_sub(speculative)?
        .checked_add(file)?
        .checked_add(purgeable)?
        .checked_mul(page)
}

#[cfg(target_os = "macos")]
mod sensors {
    use super::*;
    use std::{ffi::CStr, sync::OnceLock};
    fn read<T: Default>(name: &CStr) -> Option<T> {
        let mut out = T::default();
        let mut size = std::mem::size_of::<T>();
        // Only used for integer sysctls with exact-size output buffers.
        let ok = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                std::ptr::from_mut(&mut out).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        (ok == 0 && size == std::mem::size_of::<T>()).then_some(out)
    }
    pub fn total() -> Option<u64> {
        read(c"hw.memsize")
    }
    pub fn pressure() -> Option<Level> {
        match read::<i32>(c"kern.memorystatus_vm_pressure_level")? {
            1 => Some(Level::Normal),
            2 => Some(Level::Warning),
            4 => Some(Level::Critical),
            _ => None,
        }
    }
    #[allow(deprecated)]
    pub fn available() -> Option<u64> {
        // Cache one process-wide host port. VM statistics revision 1 ends just
        // before swapped_count and works on systems predating the newer counters.
        static HOST: OnceLock<libc::mach_port_t> = OnceLock::new();
        let host = *HOST.get_or_init(|| unsafe { libc::mach_host_self() });
        const COUNT: u32 = (std::mem::offset_of!(libc::vm_statistics64, swapped_count) / 4) as u32;
        let mut count = COUNT;
        // SAFETY: All fields are integer counters. The kernel receives the count
        // in 32-bit words and writes at most one revision into the full structure.
        unsafe {
            let mut stats: libc::vm_statistics64 = std::mem::zeroed();
            if libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                std::ptr::from_mut(&mut stats).cast(),
                &mut count,
            ) != 0
                || count < COUNT
            {
                return None;
            }
            let page = u64::try_from(libc::sysconf(libc::_SC_PAGESIZE)).ok()?;
            capacity(
                stats.free_count.into(),
                stats.speculative_count.into(),
                stats.external_page_count.into(),
                stats.purgeable_count.into(),
                page,
            )
        }
    }
}
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use linux as sensors;
#[cfg(windows)]
pub(crate) mod windows;
#[cfg(windows)]
use windows as sensors;
#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
mod sensors {
    pub fn total() -> Option<u64> {
        None
    }
    pub fn available() -> Option<u64> {
        None
    }
}

type Signal = Option<(u64, Level)>;
/// One latest-value slot. A stalled device loop never builds a queue of old signals.
struct Helper {
    last: Arc<Mutex<Signal>>,
    stop: mpsc::Sender<()>,
    thread: thread::JoinHandle<()>,
}
impl Helper {
    #[cfg(any(target_os = "macos", target_os = "linux", windows, test))]
    fn spawn(
        start: Instant,
        interval: std::time::Duration,
        mut read: impl FnMut() -> Option<Level> + Send + 'static,
    ) -> io::Result<Self> {
        let last = Arc::new(Mutex::new(
            read().map(|level| (start.elapsed().as_millis() as u64, level)),
        ));
        let out = last.clone();
        let (stop, rx) = mpsc::channel();
        let thread = thread::Builder::new()
            .name("pressure-heartbeat".into())
            .spawn(move || {
                // Linux reports the stalls of a whole interval. The signal carries the time it
                // began, so that stalls from before a cancellation never justify another one.
                let covers = cfg!(target_os = "linux") && !estimated_pressure();
                let mut began = start.elapsed().as_millis() as u64;
                while let Err(mpsc::RecvTimeoutError::Timeout) = rx.recv_timeout(interval) {
                    let now = start.elapsed().as_millis() as u64;
                    let at = if covers { began } else { now };
                    began = now;
                    let signal = read().map(|level| (at, level));
                    *out.lock().unwrap() = signal;
                }
            })?;
        Ok(Self { last, stop, thread })
    }
    fn latest(&self) -> Signal {
        if self.thread.is_finished() {
            return None;
        }
        *self.last.lock().ok()?
    }
    fn shutdown(self) {
        let _ = self.stop.send(());
        let _ = self.thread.join();
    }
}

pub type Mac = Native;
pub struct Native {
    start: Instant,
    helper: Option<Helper>,
}
impl Default for Native {
    fn default() -> Self {
        let start = Instant::now();
        #[cfg(any(target_os = "macos", target_os = "linux", windows))]
        let helper = Helper::spawn(
            start,
            std::time::Duration::from_millis(500),
            sensors::pressure,
        )
        .ok();
        #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
        let helper = None;
        Self { start, helper }
    }
}
impl Native {
    pub fn stop_helper(&mut self) {
        if let Some(helper) = self.helper.take() {
            helper.shutdown()
        }
    }
}
impl Drop for Native {
    fn drop(&mut self) {
        self.stop_helper()
    }
}
impl Platform for Native {
    fn now_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }
    fn sample(&mut self) -> Reading {
        Reading {
            footprint: footprint(),
            available: sensors::available(),
            signal: self.helper.as_ref().and_then(Helper::latest),
        }
    }
}
pub fn physical_bytes() -> Option<u64> {
    sensors::total()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stale_signal() {
        let r = Reading {
            signal: Some((0, Level::Normal)),
            ..Default::default()
        };
        assert_eq!(r.level(1999), Level::Normal);
        assert_eq!(r.level(2000), Level::Warning);
        assert_eq!(capacity(10, 2, 3, 1, 4096), Some(49152));
        assert_eq!(capacity(1, 2, 3, 1, 4096), None);
    }
    #[test]
    fn heartbeat_without_polling_and_stoppage() {
        let start = Instant::now();
        let (tx, rx) = mpsc::channel();
        let helper = Helper::spawn(start, std::time::Duration::from_millis(10), move || {
            let _ = tx.send(());
            Some(Level::Normal)
        })
        .unwrap();
        let mut mac = Mac {
            start,
            helper: Some(helper),
        };
        for _ in 0..3 {
            rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap()
        }
        assert!(mac.sample().signal.unwrap().0 >= 10);
        let stopped = Instant::now();
        mac.stop_helper();
        let sample = mac.sample();
        assert!(sample.signal.is_none());
        assert_eq!(sample.level(mac.now_ms()), Level::Warning);
        assert!(stopped.elapsed() < std::time::Duration::from_secs(2));
    }
    #[cfg(target_os = "macos")]
    #[test]
    fn live_macos_readings() {
        let mut mac = Mac::default();
        let reading = mac.sample();
        assert!(reading.footprint.unwrap() > 0);
        assert!(reading.available.unwrap() <= physical_bytes().unwrap());
        assert!(reading.signal.is_some());
        mac.stop_helper();
        assert!(mac.sample().signal.is_none())
    }
}

/// Backend device pools, rather than installed hardware, determine the
/// accounting domain of OS memory.
pub fn system_pool(separate_gpu: bool) -> &'static str {
    if separate_gpu { "host" } else { "unified" }
}
#[test]
fn discrete_backend_keeps_host_and_device_separate() {
    assert_eq!(system_pool(true), "host");
    assert_eq!(system_pool(false), "unified");
}

pub fn estimated_pressure() -> bool {
    #[cfg(target_os = "linux")]
    {
        linux::estimated()
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}
