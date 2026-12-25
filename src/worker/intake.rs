//! Read commands independently of device and tokenization latency.
//! This module runs only in a child process. EOF means the parent is gone.
use super::*;
use std::{
    process,
    sync::atomic::{AtomicBool, Ordering},
};
type Work = (Message, Result<Vec<u32>, String>);
#[derive(Default)]
pub(super) struct Intake {
    ready: AtomicBool,
    pending: Mutex<BTreeMap<String, u64>>,
}
fn terminate(code: i32) -> ! {
    process::exit(code)
}
fn write(m: Message) {
    if emit(m).is_err() {
        terminate(0)
    }
}
fn canceled(id: String, reason: String) -> Message {
    let code = if reason == "canceled_shutdown" {
        "draining"
    } else {
        "request_canceled"
    };
    fail(id, code, Some(reason))
}
impl Intake {
    pub(super) fn start(
        self: &Arc<Self>,
        output: mpsc::Sender<Work>,
    ) -> mpsc::Receiver<(u64, Message)> {
        let (jobs, rx) = mpsc::channel();
        let shared = self.clone();
        thread::spawn(move || {
            let mut loaded = false;
            let mut greeted = false;
            let mut draining = false;
            let mut ticket = 0;
            let forward = |m| {
                if output.send((m, Ok(vec![]))).is_err() {
                    terminate(0)
                }
            };
            loop {
                let (version, msg) = match crate::protocol::read_frame(io::stdin()) {
                    Ok(frame) => frame,
                    Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => terminate(0),
                    Err(_) => terminate(2),
                };
                let ready = shared.ready.load(Ordering::Acquire);
                let phase = if draining {
                    "draining"
                } else if ready {
                    "ready"
                } else if loaded {
                    "loading"
                } else {
                    "starting"
                };
                if matches!(msg, Hello) {
                    write(Hello);
                    write(state(phase, ""))
                }
                if version != 1 {
                    eprintln!("protocol version {version} does not match 1");
                    terminate(2)
                }
                match msg {
                    Hello => {
                        if !greeted {
                            greeted = true;
                            thread::spawn(|| {
                                loop {
                                    thread::sleep(Duration::from_secs(1));
                                    write(Heartbeat)
                                }
                            });
                        }
                    }
                    Load { .. } if !loaded => {
                        loaded = true;
                        forward(msg)
                    }
                    Submit { ref request_id, .. } => {
                        if !ready || draining {
                            write(if draining {
                                canceled(request_id.clone(), "canceled_shutdown".into())
                            } else {
                                fail(request_id.clone(), "loading", None)
                            });
                            continue;
                        }
                        let mut pending = shared.pending.lock().unwrap();
                        if pending.contains_key(request_id) {
                            write(fail(request_id.clone(), "duplicate_request_id", None));
                            continue;
                        }
                        ticket += 1;
                        pending.insert(request_id.clone(), ticket);
                        if jobs.send((ticket, msg)).is_err() {
                            terminate(1)
                        }
                    }
                    Cancel { request_id, reason } => {
                        if shared.pending.lock().unwrap().remove(&request_id).is_some() {
                            write(canceled(
                                request_id,
                                reason.unwrap_or_else(|| "canceled_client".into()),
                            ))
                        } else if ready {
                            forward(Cancel { request_id, reason })
                        }
                    }
                    Drain { .. } => {
                        draining = true;
                        for (id, _) in std::mem::take(&mut *shared.pending.lock().unwrap()) {
                            write(canceled(id, "canceled_shutdown".into()))
                        }
                        if !ready {
                            write(state("draining", ""));
                            terminate(0)
                        }
                        forward(msg)
                    }
                    GetStatus { call_id } if !ready => write(Status {
                        call_id,
                        report: json!({"state":phase,"state_reason":"","model":null,"generation":1,"pressure":"unknown","pressure_source":"estimated"}),
                    }),
                    GetStatus { .. } => forward(msg),
                    SetClass { .. }
                    | PauseGroup { .. }
                    | ResumeGroup { .. }
                    | PreviewBudget { .. }
                    | ApplyBudget { .. }
                        if ready && !draining =>
                    {
                        forward(msg)
                    }
                    SetClass { call_id, .. }
                    | PauseGroup { call_id, .. }
                    | ResumeGroup { call_id, .. }
                    | PreviewBudget { call_id, .. }
                    | ApplyBudget { call_id, .. } => write(Reply {
                        call_id,
                        error: Some("invalid_state".into()),
                        message: "Live controls are unavailable.".into(),
                        projected: Default::default(),
                        generation: None,
                        blockers: vec![],
                    }),
                    _ => terminate(2),
                }
            }
        });
        rx
    }
    pub(super) fn tokenize(
        self: &Arc<Self>,
        jobs: mpsc::Receiver<(u64, Message)>,
        output: mpsc::Sender<Work>,
        tokenizer: Option<Shared>,
    ) {
        let shared = self.clone();
        thread::spawn(move || {
            while let Ok((ticket, msg)) = jobs.recv() {
                let Submit {
                    ref request_id,
                    ref messages,
                    ..
                } = msg
                else {
                    continue;
                };
                if shared.pending.lock().unwrap().get(request_id) != Some(&ticket) {
                    continue;
                }
                let prompt = if messages.is_empty()
                    || messages
                        .iter()
                        .any(|m| !matches!(m.role.as_str(), "user" | "assistant" | "system"))
                {
                    Err("invalid chat".into())
                } else if let Some(d) = &tokenizer {
                    d.lock().unwrap().render(
                        &messages
                            .iter()
                            .map(|m| (m.role.clone(), m.content.clone()))
                            .collect::<Vec<_>>(),
                    )
                } else {
                    Ok(messages
                        .iter()
                        .flat_map(|m| m.content.bytes().map(u32::from))
                        .collect())
                };
                let mut pending = shared.pending.lock().unwrap();
                if pending.get(request_id) != Some(&ticket) {
                    continue;
                }
                pending.remove(request_id);
                if prompt.is_ok() {
                    write(Reply {
                        call_id: request_id.clone(),
                        generation: None,
                        error: None,
                        projected: Default::default(),
                        message: String::new(),
                        blockers: vec![],
                    })
                }
                if output.send((msg, prompt)).is_err() {
                    return;
                }
            }
        });
        self.ready.store(true, Ordering::Release);
    }
    pub(super) fn fail_pending(&self) {
        self.ready.store(false, Ordering::Release);
        for (id, _) in std::mem::take(&mut *self.pending.lock().unwrap()) {
            write(fail(id, "device_unavailable", Some("failed_worker".into())))
        }
    }
}
