//! One supervised worker. A gateway should continuously drive next_event, even
//! when there are no active streams. Submissions are never retried after a crash.
use crate::protocol::{self, Message};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    io::{self, Error, ErrorKind},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::mpsc::{self, Receiver, SyncSender},
    thread,
    time::{Duration, Instant},
};
const TIMEOUT: Duration = Duration::from_secs(60);
const PROBE: &str = "__supervisor_probe";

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
        static LOAD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _loading = LOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut command = Command::new(binary);
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x200);
        }
        let mut child = command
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
        let until = Instant::now() + Duration::from_secs(900);
        loop {
            match process.read(until.saturating_duration_since(Instant::now()))? {
                ready @ Message::Ready { .. } => return Ok((process, ready)),
                Message::Heartbeat => (),
                Message::State { state, .. } if state == "loading" || state == "starting" => (),
                Message::State { reason, .. } => {
                    return Err(Error::new(ErrorKind::InvalidInput, reason));
                }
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
    unsent: VecDeque<Message>,
    tokenizing: BTreeSet<String>,
    jobs: usize,
    waiting_bodies: usize,
    calls: BTreeSet<String>,
    applying: BTreeMap<String, crate::budgets::Budgets>,
    events: VecDeque<Message>,
    draining: bool,
    started: Instant,
    delay: Duration,
    state: String,
    alias: String,
    clients: BTreeMap<String, String>,
    starts: u64,
    due: Instant,
    probe: Option<Instant>,
    deadline: Option<Instant>,
    permanent: bool,
    failures: u8,
    heard: Instant,
}
fn fatal(e: &Error) -> bool {
    matches!(
        e.kind(),
        ErrorKind::InvalidData
            | ErrorKind::InvalidInput
            | ErrorKind::NotFound
            | ErrorKind::PermissionDenied
    )
}
impl Supervisor {
    pub fn start(binary: impl AsRef<Path>, load: Message) -> io::Result<Self> {
        if !matches!(load, Message::Load { .. }) {
            return Err(ErrorKind::InvalidInput.into());
        }
        let binary = binary.as_ref().to_owned();
        let Message::Load { model, limits, .. } = &load else {
            unreachable!()
        };
        let alias = model.alias.clone();
        let limits = limits.get("intake").unwrap_or(limits);
        let jobs = limits["tokenization_jobs"].as_u64().unwrap_or(2).max(1) as usize;
        let waiting_bodies = limits["waiting_bodies"].as_u64().unwrap_or(8) as usize;
        let mut starts = 0;
        let mut delay = Duration::from_secs(1);
        let process = loop {
            starts += 1;
            match Process::start(&binary, load.clone()) {
                Ok((process, _)) => break process,
                Err(e) if starts >= 5 || fatal(&e) => return Err(e),
                Err(_) => {
                    thread::sleep(delay);
                    delay *= 2;
                }
            }
        };
        Ok(Self {
            binary,
            load,
            process: Some(process),
            requests: BTreeSet::new(),
            jobs,
            waiting_bodies,
            unsent: VecDeque::new(),
            tokenizing: BTreeSet::new(),
            calls: BTreeSet::new(),
            applying: Default::default(),
            events: VecDeque::new(),
            draining: false,
            started: Instant::now(),
            delay,
            alias,
            starts,
            state: "ready".into(),
            clients: BTreeMap::new(),
            due: Instant::now() + Duration::from_secs(5),
            probe: None,
            deadline: None,
            permanent: false,
            failures: 0,
            heard: Instant::now(),
        })
    }
    pub fn ready(&self) -> bool {
        self.process.is_some()
            && !self.draining
            && matches!(self.state.as_str(), "ready" | "constrained")
    }
    pub fn state(&self) -> &str {
        &self.state
    }
    pub fn intake_config(&self) -> serde_json::Value {
        let Message::Load { limits, .. } = &self.load else {
            unreachable!()
        };
        limits.get("intake").unwrap_or(limits).clone()
    }
    pub fn models(&self) -> &[String] {
        std::slice::from_ref(&self.alias)
    }
    pub fn starts(&self) -> u64 {
        self.starts
    }
    pub fn restarts(&self) -> u64 {
        self.starts - 1
    }
    pub fn cancel_clients(&mut self, revoked: &BTreeSet<String>) -> io::Result<()> {
        let ids: Vec<_> = self
            .clients
            .iter()
            .filter(|(_, c)| revoked.contains(*c))
            .map(|(id, _)| id.clone())
            .collect();
        for request_id in ids {
            self.send(Message::Cancel {
                request_id,
                reason: Some("canceled_operator".into()),
            })?;
        }
        Ok(())
    }
    pub fn stop(&mut self, grace_s: f64) -> io::Result<()> {
        if self.process.is_none() {
            self.draining = true;
            self.state = "stopped".into();
            return Ok(());
        }
        if !self.draining {
            self.send(Message::Drain { grace_s })?;
        }
        while self.process.is_some() {
            self.next_event()?;
        }
        Ok(())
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
        if self.process.is_none() || self.draining {
            return Err(ErrorKind::NotConnected.into());
        }
        if let Message::Submit {
            request_id,
            client_id,
            ..
        } = &message
        {
            if self.requests.contains(request_id)
                || self.calls.contains(request_id)
                || request_id == PROBE
            {
                return Err(ErrorKind::AlreadyExists.into());
            }
            if self.unsent.len() >= self.waiting_bodies
                && (!self.unsent.is_empty() || self.tokenizing.len() >= self.jobs)
            {
                return Err(ErrorKind::WouldBlock.into());
            }
            self.clients.insert(request_id.clone(), client_id.clone());
            self.requests.insert(request_id.clone());
            self.unsent.push_back(message);
            self.send_waiting();
            return Ok(());
        }
        if let Message::Cancel { request_id, reason } = &message {
            if let Some(i) = self
                .unsent
                .iter()
                .position(|m| matches!(m, Message::Submit{request_id:id,..} if id==request_id))
            {
                self.cancel_waiting(i, reason.as_deref().unwrap_or("canceled_client"));
                return Ok(());
            }
            if !self.requests.contains(request_id) {
                return Ok(());
            }
        }
        let deadline = if let Message::Drain { grace_s } = &message {
            let margin = if *grace_s == 0.0 { 1.0 } else { 10.0 };
            if !grace_s.is_finite() || !(0.0..=86400.).contains(grace_s) {
                return Err(ErrorKind::InvalidInput.into());
            }
            Some(Instant::now() + Duration::from_secs_f64(grace_s + margin))
        } else {
            None
        };
        let tracking = match &message {
            Message::SetClass { call_id, .. }
            | Message::PauseGroup { call_id, .. }
            | Message::ResumeGroup { call_id, .. }
            | Message::ApplyBudget { call_id, .. }
            | Message::PreviewBudget { call_id, .. }
            | Message::GetStatus { call_id } => Some((&mut self.calls, call_id.clone())),
            Message::Cancel { .. } | Message::Drain { .. } => None,
            _ => return Err(ErrorKind::InvalidInput.into()),
        };
        if tracking
            .as_ref()
            .is_some_and(|(set, id)| set.contains(id) || self.requests.contains(id) || id == PROBE)
        {
            return Err(ErrorKind::AlreadyExists.into());
        }
        let drain = matches!(message, Message::Drain { .. });
        let applying = if let Message::ApplyBudget {
            call_id, budgets, ..
        } = &message
        {
            Some((call_id.clone(), budgets.clone()))
        } else {
            None
        };
        self.process.as_ref().unwrap().write(message)?;
        if let Some((call, b)) = applying {
            self.applying.insert(call, b);
        }
        if let Some((set, id)) = tracking {
            set.insert(id);
        }
        self.draining = drain;
        if drain {
            while !self.unsent.is_empty() {
                self.cancel_waiting(0, "canceled_shutdown")
            }
            self.state = "draining".into();
            self.deadline = deadline;
        }
        Ok(())
    }
    /// Unacknowledged tokenizations and pending requests, respectively.
    pub fn intake(&self) -> (usize, usize) {
        (self.tokenizing.len(), self.unsent.len())
    }
    fn cancel_waiting(&mut self, index: usize, reason: &str) {
        if let Some(Message::Submit { request_id, .. }) = self.unsent.remove(index) {
            self.requests.remove(&request_id);
            self.clients.remove(&request_id);
            self.events.push_back(Message::Failed {
                request_id,
                code: "request_canceled".into(),
                reason: Some(reason.into()),
                message: "Request canceled".into(),
                param: None,
            });
        }
    }
    fn send_waiting(&mut self) {
        let Some(p) = &self.process else { return };
        while self.tokenizing.len() < self.jobs {
            let Some(message) = self.unsent.pop_front() else {
                break;
            };
            let Message::Submit { request_id, .. } = &message else {
                unreachable!()
            };
            let id = request_id.clone();
            match p.input.try_send(message) {
                Ok(()) => {
                    self.tokenizing.insert(id);
                }
                Err(mpsc::TrySendError::Full(m) | mpsc::TrySendError::Disconnected(m)) => {
                    // Retry at the next worker event. On disconnect lost() fails every
                    // registered request, including those never sent to the child.
                    self.unsent.push_front(m);
                    break;
                }
            }
        }
    }
    fn lost(&mut self, error: Error) {
        self.unsent.clear();
        self.tokenizing.clear();
        self.applying.clear();
        self.process.take();
        self.state = if self.draining { "stopped" } else { "failed" }.into();
        self.clients.clear();
        self.probe = None;
        if self.started.elapsed() > Duration::from_secs(60) {
            self.delay = Duration::from_secs(1)
        }
        for request_id in std::mem::take(&mut self.requests) {
            self.events.push_back(Message::Failed {
                request_id,
                code: if self.draining {
                    "request_canceled"
                } else {
                    "device_unavailable"
                }
                .into(),
                message: "Worker disconnected".into(),
                reason: Some(
                    if self.draining {
                        "canceled_shutdown"
                    } else {
                        "failed_worker"
                    }
                    .into(),
                ),
                param: None,
            });
        }
        for call_id in std::mem::take(&mut self.calls) {
            self.events.push_back(Message::Reply {
                call_id,
                error: Some("invalid_state".into()),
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
        self.poll_event(TIMEOUT)
    }
    pub fn clients(&self) -> BTreeSet<String> {
        self.clients.values().cloned().collect()
    }
    pub fn poll_event(&mut self, interval: Duration) -> io::Result<Message> {
        if let Some(m) = self.events.pop_front() {
            return Ok(m);
        }
        let Some(p) = &self.process else {
            if self.draining || self.permanent {
                return Err(ErrorKind::NotConnected.into());
            }
            thread::sleep(self.delay);
            self.starts += 1;
            self.delay = (self.delay * 2).min(Duration::from_secs(60));
            return match Process::start(&self.binary, self.load.clone()) {
                Ok((p, ready)) => {
                    self.started = Instant::now();
                    self.heard = self.started;
                    self.state = "ready".into();
                    self.failures = 0;
                    self.due = self.started + Duration::from_secs(5);
                    self.process = Some(p);
                    Ok(ready)
                }
                Err(e) => {
                    self.failures += 1;
                    self.permanent = fatal(&e) || self.failures >= 5;
                    Ok(Message::State {
                        state: if self.permanent {
                            "failed"
                        } else {
                            "restarting"
                        }
                        .into(),
                        reason: "Worker could not reload".into(),
                    })
                }
            };
        };
        let now = Instant::now();
        let timeout = self
            .deadline
            .map_or(TIMEOUT, |d| d.saturating_duration_since(now).min(TIMEOUT));
        let stalled = self
            .probe
            .is_some_and(|t| t.elapsed() >= Duration::from_secs(300));
        if timeout.is_zero() || stalled {
            self.lost(ErrorKind::TimedOut.into());
            return Ok(self.events.pop_front().unwrap());
        }
        if !self.draining
            && self.probe.is_none()
            && now >= self.due
            && p.write(Message::GetStatus {
                call_id: PROBE.into(),
            })
            .is_ok()
        {
            self.probe = Some(now);
        }
        match p.read(timeout.min(interval)) {
            Err(e) if e.kind() == ErrorKind::TimedOut && self.heard.elapsed() < TIMEOUT => {
                Ok(Message::Heartbeat)
            }
            Ok(m) => {
                self.heard = Instant::now();
                match &m {
                    Message::Queued { request_id, .. }
                    | Message::Admitted { request_id, .. }
                    | Message::Delta { request_id, .. }
                    | Message::Finished { request_id, .. }
                    | Message::Failed { request_id, .. }
                    | Message::Reply {
                        call_id: request_id,
                        ..
                    } => {
                        self.tokenizing.remove(request_id);
                    }
                    _ => (),
                }
                self.send_waiting();
                match &m {
                    Message::Finished { request_id, .. } | Message::Failed { request_id, .. } => {
                        self.requests.remove(request_id);
                        self.clients.remove(request_id);
                    }
                    Message::State { state, .. } if !self.draining => {
                        self.state = state.clone();
                    }
                    Message::Status { call_id, report } if call_id == PROBE => {
                        self.probe = None;
                        self.due = Instant::now() + Duration::from_secs(5);
                        if !self.draining
                            && let Some(s) = report["state"].as_str()
                        {
                            self.state = s.into()
                        }
                        return Ok(Message::Heartbeat);
                    }
                    Message::Reply { call_id, .. } | Message::Status { call_id, .. } => {
                        self.calls.remove(call_id);
                        if let Some(b) = self.applying.remove(call_id)
                            && let Message::Reply {
                                error: None,
                                generation: Some(n),
                                ..
                            } = &m
                            && let Message::Load {
                                limits, budgets, ..
                            } = &mut self.load
                        {
                            *budgets = Some(b);
                            if limits.is_null() {
                                *limits = serde_json::json!({});
                            }
                            limits["generation"] = (*n).into();
                        }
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
