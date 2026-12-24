//! One supervised worker. A gateway should continuously drive next_event, even
//! when there are no active streams. Submissions are never retried after a crash.
use crate::protocol::{self, Message};
use std::{
    collections::{BTreeSet, VecDeque},
    io::{self, Error, ErrorKind},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::mpsc::{self, Receiver, SyncSender},
    thread,
    time::{Duration, Instant},
};
const TIMEOUT: Duration = Duration::from_secs(10);

struct Process {
    child: Child,
    input: SyncSender<Message>,
    output: Receiver<io::Result<Message>>,
}
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Process {
    fn start(binary: &Path, load: Message) -> io::Result<(Self, Message)> {
        let mut child = Command::new(binary)
            .arg("worker")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut stdin = child.stdin.take().unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let (input, outbound) = mpsc::sync_channel(128);
        let (events, output) = mpsc::sync_channel(256);
        let process = Self {
            child,
            input,
            output,
        };
        let failed = events.clone();
        thread::Builder::new()
            .name("worker-writer".into())
            .spawn(move || {
                while let Ok(m) = outbound.recv() {
                    if let Err(e) = protocol::send(&mut stdin, m) {
                        let _ = failed.send(Err(e));
                        break;
                    }
                }
            })?;
        thread::Builder::new()
            .name("worker-reader".into())
            .spawn(move || {
                loop {
                    let frame = protocol::receive(&mut stdout);
                    let end = frame.is_err();
                    if events.send(frame).is_err() || end {
                        break;
                    }
                }
            })?;
        process.write(Message::Hello)?;
        if !matches!(process.read(TIMEOUT)?, Message::Hello) {
            return Err(Error::new(ErrorKind::InvalidData, "expected worker hello"));
        }
        process.write(load)?;
        let until = Instant::now() + Duration::from_secs(300);
        loop {
            match process.read(until.saturating_duration_since(Instant::now()))? {
                ready @ Message::Ready { .. } => return Ok((process, ready)),
                Message::Heartbeat => (),
                Message::State { state, .. } if state == "loading" => (),
                Message::State { reason, .. } => return Err(Error::other(reason)),
                _ => {
                    return Err(Error::new(
                        ErrorKind::InvalidData,
                        "unexpected worker load response",
                    ));
                }
            }
            if Instant::now() >= until {
                return Err(ErrorKind::TimedOut.into());
            }
        }
    }
    fn read(&self, timeout: Duration) -> io::Result<Message> {
        self.output.recv_timeout(timeout).map_err(|e| match e {
            mpsc::RecvTimeoutError::Timeout => ErrorKind::TimedOut,
            mpsc::RecvTimeoutError::Disconnected => ErrorKind::UnexpectedEof,
        })?
    }
    fn write(&self, m: Message) -> io::Result<()> {
        self.input.try_send(m).map_err(|e| match e {
            mpsc::TrySendError::Full(_) => ErrorKind::WouldBlock.into(),
            mpsc::TrySendError::Disconnected(_) => ErrorKind::BrokenPipe.into(),
        })
    }
}

pub struct Supervisor {
    binary: PathBuf,
    load: Message,
    process: Option<Process>,
    requests: BTreeSet<String>,
    calls: BTreeSet<String>,
    events: VecDeque<Message>,
    draining: bool,
    started: Instant,
    delay: Duration,
}
impl Supervisor {
    pub fn start(binary: impl AsRef<Path>, load: Message) -> io::Result<Self> {
        if !matches!(load, Message::Load { .. }) {
            return Err(ErrorKind::InvalidInput.into());
        }
        let binary = binary.as_ref().to_owned();
        let (process, _) = Process::start(&binary, load.clone())?;
        Ok(Self {
            binary,
            load,
            process: Some(process),
            requests: BTreeSet::new(),
            calls: BTreeSet::new(),
            events: VecDeque::new(),
            draining: false,
            started: Instant::now(),
            delay: Duration::from_millis(100),
        })
    }
    pub fn ready(&self) -> bool {
        self.process.is_some() && !self.draining
    }
    pub fn pid(&self) -> Option<u32> {
        self.process.as_ref().map(|p| p.child.id())
    }
    pub fn kill(&mut self) -> io::Result<()> {
        self.process
            .as_mut()
            .ok_or(ErrorKind::NotConnected)?
            .child
            .kill()
    }
    pub fn send(&mut self, message: Message) -> io::Result<()> {
        if !self.ready() {
            return Err(ErrorKind::NotConnected.into());
        }
        let tracking = match &message {
            Message::Submit { request_id, .. } => Some((&mut self.requests, request_id.clone())),
            Message::SetClass { call_id, .. }
            | Message::PauseGroup { call_id, .. }
            | Message::ResumeGroup { call_id, .. }
            | Message::ApplyBudget { call_id, .. }
            | Message::PreviewBudget { call_id, .. }
            | Message::GetStatus { call_id } => Some((&mut self.calls, call_id.clone())),
            Message::Cancel { .. } | Message::Drain { .. } => None,
            _ => return Err(ErrorKind::InvalidInput.into()),
        };
        if tracking.as_ref().is_some_and(|(set, id)| set.contains(id)) {
            return Err(ErrorKind::AlreadyExists.into());
        }
        let drain = matches!(message, Message::Drain { .. });
        self.process.as_ref().unwrap().write(message)?;
        if let Some((set, id)) = tracking {
            set.insert(id);
        }
        self.draining = drain;
        Ok(())
    }
    fn lost(&mut self, error: Error) {
        self.process.take();
        if self.started.elapsed() > Duration::from_secs(30) {
            self.delay = Duration::from_millis(100)
        }
        for request_id in std::mem::take(&mut self.requests) {
            self.events.push_back(Message::Failed {
                request_id,
                code: "device_unavailable".into(),
                message: "Worker disconnected".into(),
                reason: Some("failed_worker".into()),
                param: None,
            });
        }
        for call_id in std::mem::take(&mut self.calls) {
            self.events.push_back(Message::Reply {
                call_id,
                error: Some("device_unavailable".into()),
                message: "Worker disconnected".into(),
                generation: None,
                blockers: vec![],
                projected: Default::default(),
            });
        }
        self.events.push_back(Message::State {
            state: if self.draining {
                "stopped"
            } else {
                "restarting"
            }
            .into(),
            reason: if self.draining {
                String::new()
            } else {
                error.to_string()
            },
        });
    }
    /// Returns one event. After a stopped state, further reads return NotConnected.
    pub fn next_event(&mut self) -> io::Result<Message> {
        if let Some(m) = self.events.pop_front() {
            return Ok(m);
        }
        let Some(p) = &self.process else {
            if self.draining {
                return Err(ErrorKind::NotConnected.into());
            }
            thread::sleep(self.delay);
            self.delay = (self.delay * 2).min(Duration::from_secs(10));
            return match Process::start(&self.binary, self.load.clone()) {
                Ok((p, ready)) => {
                    self.started = Instant::now();
                    self.process = Some(p);
                    Ok(ready)
                }
                Err(e) => Ok(Message::State {
                    state: "restarting".into(),
                    reason: e.to_string(),
                }),
            };
        };
        match p.read(TIMEOUT) {
            Ok(m) => {
                match &m {
                    Message::Finished { request_id, .. } | Message::Failed { request_id, .. } => {
                        self.requests.remove(request_id);
                    }
                    Message::Reply { call_id, .. } | Message::Status { call_id, .. } => {
                        self.calls.remove(call_id);
                    }
                    _ => (),
                }
                Ok(m)
            }
            Err(e) => {
                self.lost(e);
                Ok(self.events.pop_front().unwrap())
            }
        }
    }
}
