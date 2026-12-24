use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    io::{self, ErrorKind, Read, Write},
};
type Budgets = BTreeMap<String, u64>;
#[derive(Serialize, Deserialize, Clone)]
pub struct Chat {
    pub role: String,
    pub content: String,
}
#[derive(Serialize, Deserialize, Clone)]
pub struct Model {
    pub alias: String,
    pub backend: String,
    pub path: String,
    pub revision: String,
}
#[derive(Serialize, Deserialize, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Message {
    Hello,
    Load {
        model: Model,
        budgets: Option<Budgets>,
        #[serde(default)]
        limits: Value,
        #[serde(default)]
        victim_order: u8,
    },
    Submit {
        request_id: String,
        client_id: String,
        service_class: String,
        messages: Vec<Chat>,
        max_output_tokens: std::num::NonZeroU64,
        #[serde(default)]
        sampling: Value,
        #[serde(default)]
        stop: Vec<String>,
    },
    Cancel {
        request_id: String,
        reason: Option<String>,
    },
    SetClass {
        request_id: String,
        call_id: String,
        service_class: String,
    },
    PauseGroup {
        call_id: String,
        group_id: u64,
        version: u64,
    },
    ResumeGroup {
        call_id: String,
        group_id: u64,
        version: u64,
    },
    PreviewBudget {
        call_id: String,
        budgets: Budgets,
        generation: u64,
    },
    ApplyBudget {
        call_id: String,
        budgets: Budgets,
        generation: u64,
    },
    GetStatus {
        call_id: String,
    },
    Drain {
        grace_s: f64,
    },
    Ready {
        model: Value,
    },
    State {
        state: String,
        #[serde(default)]
        reason: String,
    },
    Queued {
        request_id: String,
        prompt_tokens: u64,
        reason: Option<String>,
    },
    Admitted {
        request_id: String,
        prompt_tokens: u64,
        reason: String,
    },
    Delta {
        request_id: String,
        text: String,
        completion_tokens: u64,
    },
    Finished {
        request_id: String,
        finish_reason: String,
        usage: Value,
    },
    Failed {
        request_id: String,
        code: String,
        message: String,
        reason: Option<String>,
        param: Option<String>,
    },
    Status {
        call_id: String,
        report: Value,
    },
    Reply {
        call_id: String,
        error: Option<String>,
        #[serde(default)]
        message: String,
        #[serde(default)]
        projected: Budgets,
        #[serde(default)]
        blockers: Vec<String>,
        generation: Option<u64>,
    },
    Heartbeat,
}
#[derive(Serialize, Deserialize)]
struct Envelope {
    protocol_version: u32,
    #[serde(flatten)]
    message: Message,
}
const MAX: usize = 16 << 20;
pub fn send(mut w: impl Write, message: Message) -> io::Result<()> {
    let bytes = serde_json::to_vec(&Envelope {
        protocol_version: 1,
        message,
    })?;
    if bytes.len() > MAX {
        return Err(io::Error::new(ErrorKind::InvalidInput, "frame too large"));
    }
    w.write_all(&(bytes.len() as u32).to_be_bytes())?;
    w.write_all(&bytes)?;
    w.flush()
}
pub fn receive(r: impl Read) -> io::Result<Message> {
    let (version, msg) = read_frame(r)?;
    if version != 1 {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "expected protocol version 1",
        ));
    }
    Ok(msg)
}
pub(crate) fn read_frame(mut r: impl Read) -> io::Result<(u32, Message)> {
    let mut head = [0; 4];
    r.read_exact(&mut head)?;
    let n = u32::from_be_bytes(head) as usize;
    if n > MAX {
        return Err(io::Error::new(ErrorKind::InvalidData, "frame too large"));
    }
    let mut body = vec![0; n];
    r.read_exact(&mut body)?;
    let frame: Envelope = serde_json::from_slice(&body)?;
    if matches!(
        frame.message,
        Message::Load {
            victim_order: 5..,
            ..
        }
    ) || matches!(frame.message,Message::Drain{grace_s} if grace_s<0.)
    {
        return Err(io::Error::from(ErrorKind::InvalidData));
    }
    Ok((frame.protocol_version, frame.message))
}
pub trait WorkerClient {
    fn exchange(&mut self, request: Message) -> io::Result<Vec<Message>>;
}
pub struct FakeWorker(pub std::collections::VecDeque<Vec<Message>>);
impl WorkerClient for FakeWorker {
    fn exchange(&mut self, _: Message) -> io::Result<Vec<Message>> {
        self.0
            .pop_front()
            .ok_or_else(|| io::Error::from(ErrorKind::UnexpectedEof))
    }
}
pub trait Authenticator {
    fn authorize(&self, key: &str, scope: &str) -> bool;
}
pub trait RequestRegistry {
    fn register(&mut self, id: &str) -> bool;
    fn finish(&mut self, id: &str);
}
pub struct GatewayContext<A: Authenticator, W: WorkerClient, R: RequestRegistry> {
    pub auth: A,
    pub worker: W,
    pub requests: R,
}
#[test]
fn framing() {
    let mut v = vec![];
    send(&mut v, Message::Hello).unwrap();
    assert!(matches!(receive(&v[..]), Ok(Message::Hello)));
    for s in [
        r#"{"protocol_version":2,"type":"hello"}"#,
        r#"{"protocol_version":1,"type":"unknown"}"#,
    ] {
        let mut v = (s.len() as u32).to_be_bytes().to_vec();
        v.extend(s.as_bytes());
        assert!(receive(&v[..]).is_err());
    }
    assert!(receive(&[255u8; 4][..]).is_err());
}

#[derive(Default)]
pub struct FakeRegistry(std::collections::BTreeSet<String>);
impl RequestRegistry for FakeRegistry {
    fn register(&mut self, id: &str) -> bool {
        self.0.insert(id.to_owned())
    }
    fn finish(&mut self, id: &str) {
        self.0.remove(id);
    }
}
pub struct FakeAuth(pub BTreeMap<String, Vec<String>>);
impl Authenticator for FakeAuth {
    fn authorize(&self, key: &str, scope: &str) -> bool {
        self.0
            .get(key)
            .is_some_and(|s| s.iter().any(|x| x == scope))
    }
}
