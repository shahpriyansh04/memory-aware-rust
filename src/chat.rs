//! Request multiplexing, validation and OpenAI-compatible HTTP responses.
use crate::{
    app::App,
    protocol::{Chat, Message},
    security::Principal,
    supervisor::Supervisor,
};
use axum::{
    Extension, Json, Router,
    body::Body,
    extract::{Request, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeSet, HashMap},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc;
struct Tx {
    tx: mpsc::Sender<(Message, usize)>,
    used: Arc<std::sync::atomic::AtomicUsize>,
    max: usize,
}
struct Rx {
    rx: mpsc::Receiver<(Message, usize)>,
    used: Arc<std::sync::atomic::AtomicUsize>,
}
impl Tx {
    fn try_send(&self, msg: Message) -> Result<(), ()> {
        let size = match &msg {
            Message::Delta { text, .. } => text.len() + 192,
            _ => 128,
        };
        // This runs on the supervisor thread. Allow the HTTP task a scheduling
        // turn when several events arrive together, without growing the queue.
        let deadline = std::time::Instant::now() + Duration::from_millis(5);
        loop {
            let used = self.used.load(Ordering::Relaxed);
            if (used == 0 || used.saturating_add(size) <= self.max)
                && let Ok(slot) = self.tx.try_reserve()
            {
                self.used.fetch_add(size, Ordering::Relaxed);
                slot.send((msg, size));
                return Ok(());
            }
            if self.tx.is_closed() || std::time::Instant::now() >= deadline {
                return Err(());
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }
}
impl Rx {
    async fn recv(&mut self) -> Option<Message> {
        let (msg, size) = self.rx.recv().await?;
        self.used.fetch_sub(size, Ordering::Relaxed);
        Some(msg)
    }
}
mod fleet;
pub use fleet::Allocation;
enum Command {
    Route(Message, Option<Tx>),
    Revoke(BTreeSet<String>),
}
#[derive(Clone)]
pub struct Dispatcher {
    fleet: Option<Arc<fleet::Fleet>>,
    pub registry: crate::operator::Registry,
    failure: Arc<Mutex<Option<String>>>,
    tx: std::sync::mpsc::Sender<Command>,
    models: Vec<String>,
    snapshot: Arc<Mutex<(String, BTreeSet<String>)>>,
    body_bytes: usize,
    stream_events: usize,
    stream_bytes: usize,
    intake: Arc<tokio::sync::Semaphore>,
}
pub(crate) fn unique() -> String {
    static N: AtomicU64 = AtomicU64::new(0);
    format!(
        "req-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    )
}
fn key(m: &Message) -> Option<&str> {
    use Message::*;
    match m {
        Submit { request_id, .. }
        | Queued { request_id, .. }
        | Admitted { request_id, .. }
        | Delta { request_id, .. }
        | Finished { request_id, .. }
        | Failed { request_id, .. } => Some(request_id),
        GetStatus { call_id }
        | SetClass { call_id, .. }
        | PauseGroup { call_id, .. }
        | ResumeGroup { call_id, .. }
        | ApplyBudget { call_id, .. }
        | PreviewBudget { call_id, .. }
        | Status { call_id, .. }
        | Reply { call_id, .. } => Some(call_id),
        _ => None,
    }
}
impl Dispatcher {
    pub fn new(worker: Supervisor) -> Self {
        Self::spawn(
            worker.models().to_vec(),
            worker.intake_config(),
            worker.state().into(),
            Default::default(),
            move || Ok(worker),
        )
    }
    pub fn loading(binary: std::path::PathBuf, load: Message) -> Self {
        let Message::Load { model, limits, .. } = &load else {
            panic!("expected Load")
        };
        Self::spawn(
            vec![model.alias.clone()],
            limits.get("intake").unwrap_or(limits).clone(),
            "loading".into(),
            Default::default(),
            move || Supervisor::start(binary, load),
        )
    }
    fn spawn(
        models: Vec<String>,
        cfg: Value,
        initial: String,
        registry: crate::operator::Registry,
        start: impl FnOnce() -> std::io::Result<Supervisor> + Send + 'static,
    ) -> Self {
        let limit =
            |k: &str, default: u64| cfg[k].as_u64().unwrap_or(default).clamp(1, 1 << 30) as usize;
        let (tx, rx) = std::sync::mpsc::channel();

        let records = registry.clone();
        let snapshot = Arc::new(Mutex::new((initial, BTreeSet::new())));
        let state = snapshot.clone();
        let failure = Arc::new(Mutex::new(None));
        let issue = failure.clone();
        std::thread::spawn(move || {
            let mut worker = match start() {
                Ok(w) => w,
                Err(e) => {
                    *issue.lock().unwrap() = Some(e.to_string());
                    state.lock().unwrap().0 = "failed".into();
                    return;
                }
            };
            let mut streams = HashMap::<String, Tx>::new();
            let mut controls = HashMap::<String, Tx>::new();
            loop {
                for _ in 0..64 {
                    let cmd = match rx.try_recv() {
                        Ok(c) => c,
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(_) => return,
                    };
                    match cmd {
                        Command::Revoke(ids) => {
                            let _ = worker.cancel_clients(&ids);
                        }
                        Command::Route(m, reply) => {
                            let id = key(&m).unwrap_or_default().to_owned();
                            let submit = matches!(m, Message::Submit { .. });
                            let result = if matches!(m, Message::Drain { .. })
                                && worker.state() == "draining"
                            {
                                worker.kill()
                            } else {
                                worker.send(m)
                            };
                            if let Some(reply) = reply {
                                if let Err(e) = result {
                                    let code = match e.kind() {
                                        std::io::ErrorKind::AlreadyExists => "duplicate_request_id",
                                        std::io::ErrorKind::WouldBlock => "intake_full",
                                        _ => "device_unavailable",
                                    };
                                    let failed = Message::Failed {
                                        request_id: id,
                                        code: code.into(),
                                        message: "Request unavailable".into(),
                                        reason: None,
                                        param: None,
                                    };
                                    if submit {
                                        records.event(&failed);
                                    }
                                    let _ = reply.try_send(failed);
                                } else if submit {
                                    streams.insert(id, reply);
                                } else {
                                    controls.insert(id, reply);
                                }
                            }
                        }
                    }
                }
                let m = worker.poll_event(Duration::from_millis(3));
                records.restarts(&worker.models()[0], worker.restarts());
                let mut current = worker.state();
                if current == "failed" && m.is_ok() {
                    current = "starting";
                }
                *state.lock().unwrap() = (current.into(), worker.clients());
                let Ok(m) = m else { break };
                let Some(id) = key(&m).map(str::to_owned) else {
                    continue;
                };
                if matches!(m, Message::Reply { .. } | Message::Status { .. }) {
                    if let Some(tx) = controls.remove(&id) {
                        let _ = tx.try_send(m);
                    }
                    continue;
                }
                records.event(&m);
                let terminal = matches!(m, Message::Finished { .. } | Message::Failed { .. });
                if let Some(tx) = streams.get(&id) {
                    if tx.try_send(m).is_err() {
                        let _ = worker.send(Message::Cancel {
                            request_id: id.clone(),
                            reason: Some(
                                if tx.tx.is_closed() {
                                    "canceled_client"
                                } else {
                                    "canceled_slow_consumer"
                                }
                                .into(),
                            ),
                        });
                        streams.remove(&id);
                    } else if terminal {
                        streams.remove(&id);
                    }
                }
            }
        });
        Self {
            fleet: None,
            registry,
            failure,
            tx,
            models,
            snapshot,

            body_bytes: limit("body_bytes", 4 << 20),
            stream_events: limit("stream_events", 64),
            stream_bytes: limit("stream_bytes", 256 << 10),
            intake: Arc::new(tokio::sync::Semaphore::new(limit("waiting_bodies", 8))),
        }
    }
    pub fn failure(&self) -> Option<String> {
        self.failure.lock().unwrap().clone()
    }
    pub fn models(&self) -> Vec<String> {
        self.models.clone()
    }
    pub fn state(&self) -> String {
        if let Some(f) = &self.fleet {
            let states: Vec<_> = f.workers.iter().map(Self::state).collect();
            for state in [
                "ready",
                "constrained",
                "critical",
                "draining",
                "starting",
                "loading",
                "failed",
                "stopped",
            ] {
                if states.iter().any(|s| s == state) {
                    return state.into();
                }
            }
        }
        self.snapshot.lock().unwrap().0.clone()
    }
    pub fn clients(&self) -> BTreeSet<String> {
        if let Some(f) = &self.fleet {
            return f.workers.iter().flat_map(Self::clients).collect();
        }
        self.snapshot.lock().unwrap().1.clone()
    }
    pub fn cancel_clients(&self, ids: &BTreeSet<String>) {
        if let Some(f) = &self.fleet {
            for w in &f.workers {
                w.cancel_clients(ids)
            }
            return;
        }
        let _ = self.tx.send(Command::Revoke(ids.clone()));
    }
    pub fn send(&self, m: Message) -> Result<(), String> {
        if let Some(f) = &self.fleet {
            let mut sent = false;
            for w in &f.workers {
                sent |= w.send(m.clone()).is_ok()
            }
            return sent
                .then_some(())
                .ok_or_else(|| "device_unavailable".into());
        }
        self.tx
            .send(Command::Route(m, None))
            .map_err(|_| "device_unavailable".into())
    }
    pub fn stop(&self, grace_s: f64) {
        let _ = self.send(Message::Drain { grace_s });
    }
    fn route(&self, m: Message) -> Rx {
        let (tx, rx) = mpsc::channel(self.stream_events);
        let used = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let tx = Tx {
            tx,
            used: used.clone(),
            max: self.stream_bytes,
        };
        let _ = self.tx.send(Command::Route(m, Some(tx)));
        Rx { rx, used }
    }
    pub async fn control(&self, m: Message) -> Result<Message, String> {
        let mut rx = self.route(m);
        tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .ok()
            .flatten()
            .ok_or_else(|| "device_unavailable".into())
    }
    async fn local_status(&self) -> Result<Value, String> {
        if matches!(
            self.state().as_str(),
            "loading" | "failed" | "stopped" | "starting"
        ) {
            return Ok(
                json!({"state":self.state(),"model":self.models[0],"pressure":"unknown","requests":[],"groups":[],"pools":[]}),
            );
        }
        match self
            .control(Message::GetStatus { call_id: unique() })
            .await?
        {
            Message::Status { report, .. } => Ok(report),
            _ => Err("device_unavailable".into()),
        }
    }
}
type Checked<T> = Result<T, &'static str>;
const BAD: &str = "invalid_request";
const UNSUP: &str = "unsupported_field";
fn flag(v: &Value) -> Checked<bool> {
    if v.is_null() {
        Ok(false)
    } else {
        v.as_bool().ok_or(BAD)
    }
}
/// Names the first unknown field, unless its name could be a misplaced prompt.
fn fields_at(v: &Value, names: &[&str], param: &mut String) -> Checked<()> {
    let object = v.as_object().ok_or(BAD)?;
    let Some(name) = object.keys().find(|k| !names.contains(&k.as_str())) else {
        return Ok(());
    };
    let plain = |b: u8| b.is_ascii_alphanumeric() || b"._-".contains(&b);
    if (1..=64).contains(&name.len()) && name.bytes().all(plain) {
        param.push_str(&format!(".{name}"));
    }
    Err(UNSUP)
}
fn number(v: &Value, default: f64) -> Checked<f64> {
    if v.is_null() {
        Ok(default)
    } else {
        v.as_f64().ok_or(BAD)
    }
}
pub type Validated = (Vec<Chat>, u64, Value, Vec<String>, bool, bool);
pub fn validate(v: &Value) -> Checked<Validated> {
    validate_at(v, &mut String::new())
}
fn validate_at(v: &Value, param: &mut String) -> Checked<Validated> {
    let known = &[
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "stop",
        "stream",
        "stream_options",
        "user",
        "n",
        "presence_penalty",
        "frequency_penalty",
        "logprobs",
        "tools",
        "response_format",
    ];
    if let Some(key) = v
        .as_object()
        .ok_or(BAD)?
        .keys()
        .find(|k| !known.contains(&k.as_str()))
    {
        if (1..=64).contains(&key.len())
            && key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        {
            *param = key.clone();
        }
        return Err(UNSUP);
    }

    for (k, neutral) in [
        ("n", json!(1)),
        ("presence_penalty", json!(0)),
        ("frequency_penalty", json!(0)),
        ("logprobs", json!(false)),
        ("tools", json!([])),
        ("response_format", json!({"type":"text"})),
    ] {
        if !v[k].is_null()
            && v[k] != neutral
            && !(neutral.is_number() && neutral.as_f64() == v[k].as_f64())
        {
            *param = k.into();
            return Err(UNSUP);
        }
    }
    *param = "messages".into();
    let profile = crate::catalog::lookup(v["model"].as_str().ok_or(BAD)?).ok();
    let items = v["messages"].as_array().ok_or(BAD)?;
    if !(1..=128).contains(&items.len()) {
        return Err(BAD);
    }
    let mut messages = vec![];
    for (i, m) in items.iter().enumerate() {
        *param = format!("messages[{i}]");
        fields_at(m, &["role", "content"], param)?;
        *param = format!("messages[{i}].role");
        let role = m["role"].as_str().ok_or(BAD)?;
        if (i + 1 == items.len() && role != "user")
            || !(matches!(role, "user" | "assistant") || role == "system" && i == 0)
        {
            return Err(BAD);
        }
        *param = format!("messages[{i}].content");
        let content = match &m["content"] {
            Value::String(s) => s.clone(),
            Value::Array(parts) if !parts.is_empty() => {
                let mut s = String::new();
                for (k, p) in parts.iter().enumerate() {
                    *param = format!("messages[{i}].content[{k}]");
                    let object = p.as_object().ok_or(BAD)?;
                    if object.get("type").is_none_or(|t| t != "text") {
                        param.push_str(".type");
                        return Err(UNSUP);
                    }
                    fields_at(p, &["type", "text"], param)?;
                    param.push_str(".text");
                    s.push_str(p["text"].as_str().ok_or(BAD)?)
                }
                s
            }
            _ => return Err(BAD),
        };
        messages.push(Chat {
            role: role.into(),
            content,
        });
    }
    *param = if v["max_completion_tokens"].is_null() {
        "max_tokens"
    } else {
        "max_completion_tokens"
    }
    .into();
    let n = match (&v["max_tokens"], &v["max_completion_tokens"]) {
        (Value::Null, Value::Null) => profile.as_ref().map_or(1024, |e| e.default_output_tokens),
        (x, Value::Null) | (Value::Null, x) => x.as_u64().ok_or(BAD)?,
        _ => return Err(BAD),
    };
    if !(1..=profile
        .as_ref()
        .map_or(if v["model"] == "fake" { 30000 } else { 4096 }, |e| {
            e.max_output_tokens
        }))
        .contains(&n)
    {
        return Err(BAD);
    }
    *param = "temperature".into();
    let t = number(
        &v["temperature"],
        profile.as_ref().map_or(0., |e| e.temperature),
    )?;
    if !(0.0..=2.0).contains(&t) {
        return Err(BAD);
    }
    *param = "top_p".into();
    let p = number(&v["top_p"], profile.as_ref().map_or(1., |e| e.top_p))?;
    if p <= 0. || p > 1. {
        return Err(BAD);
    }
    *param = "stop".into();
    let stop = match &v["stop"] {
        Value::Null => vec![],
        Value::String(s) => vec![s.clone()],
        Value::Array(xs) if xs.len() <= 4 => xs
            .iter()
            .map(|x| x.as_str().map(String::from).ok_or(BAD))
            .collect::<Checked<Vec<_>>>()?,
        _ => return Err(BAD),
    };
    if stop.iter().any(String::is_empty) {
        return Err(BAD);
    }
    *param = "stream".into();
    let stream = flag(&v["stream"])?;
    *param = "stream_options".into();
    if !v["stream_options"].is_null() {
        fields_at(&v["stream_options"], &["include_usage"], param)?;
        param.push_str(".include_usage");
    }
    Ok((
        messages,
        n,
        json!({"temperature":t,"top_p":p}),
        stop,
        stream,
        flag(&v["stream_options"]["include_usage"])?,
    ))
}
fn envelope(code: &str, id: &str) -> Value {
    let kind = match code {
        "queue_full" | "queue_expired" | "intake_full" => "rate_limit_error",
        "loading" | "device_unavailable" | "critical_pressure" | "draining" | "engine_error" => {
            "server_error"
        }
        _ => "invalid_request_error",
    };
    json!({"error":{"code":code,"type":kind,"message":code.replace('_'," "),"param":null},"request_id":id,"retryable":kind!="invalid_request_error"&&code!="engine_error"})
}
fn error(code: &str, id: &str) -> Response {
    let n = match code {
        "model_not_found" => 404,
        "duplicate_request_id" | "request_canceled" => 409,
        "body_too_large" => 413,
        "context_exceeded" | "budget_exceeded" => 422,
        "queue_full" | "queue_expired" | "intake_full" => 429,
        "loading" | "device_unavailable" | "critical_pressure" | "draining" => 503,
        "engine_error" => 500,
        _ => 400,
    };
    let mut r = (StatusCode::from_u16(n).unwrap(), Json(envelope(code, id))).into_response();
    if matches!(n, 429 | 503) {
        r.headers_mut().insert("retry-after", "1".parse().unwrap());
    }
    r
}
fn error_at(code: &str, id: &str, param: &str) -> Response {
    let plain = error(code, id);
    let mut body = envelope(code, id);
    if !param.is_empty() {
        body["error"]["param"] = json!(param);
    }
    (plain.status(), Json(body)).into_response()
}
/// JSON in which no object repeats a field, as two readers could then see different requests.
struct Strict(Value);
impl<'de> serde::Deserialize<'de> for Strict {
    fn deserialize<D: serde::Deserializer<'de>>(source: D) -> Result<Self, D::Error> {
        source.deserialize_any(StrictVisitor).map(Strict)
    }
}
struct StrictVisitor;
impl<'de> serde::de::Visitor<'de> for StrictVisitor {
    type Value = Value;
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("JSON without repeated fields")
    }
    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_f64<E>(self, v: f64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_str<E>(self, v: &str) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_string<E>(self, v: String) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut list: A) -> Result<Value, A::Error> {
        let mut out = vec![];
        while let Some(Strict(v)) = list.next_element()? {
            out.push(v);
        }
        Ok(out.into())
    }
    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut out = serde_json::Map::new();
        while let Some((name, Strict(v))) = map.next_entry::<String, _>()? {
            if out.insert(name, v).is_some() {
                return Err(serde::de::Error::custom("a field is repeated"));
            }
        }
        Ok(out.into())
    }
}
pub fn routes() -> Router<App> {
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
}
async fn models(State(app): State<App>, _: Extension<Principal>) -> Json<Value> {
    Json(
        json!({"object":"list","data":app.worker.models().iter().map(|alias|json!({"id":alias,"object":"model","created":0,"owned_by":"local"})).collect::<Vec<_>>()}),
    )
}
struct Guard(Dispatcher, String);
impl Drop for Guard {
    fn drop(&mut self) {
        let _ = self.0.send(Message::Cancel {
            request_id: self.1.clone(),
            reason: Some("canceled_client".into()),
        });
    }
}
async fn chat(
    State(app): State<App>,
    Extension(user): Extension<Principal>,
    req: Request,
) -> Response {
    let h = req.headers().clone();
    let name = h
        .get("x-request-id")
        .map(|v| v.to_str().unwrap_or("").to_owned())
        .unwrap_or_else(unique);
    if h.get_all("x-request-id").iter().count() > 1
        || !(1..=64).contains(&name.len())
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    {
        return error_at(BAD, "", "X-Request-ID");
    }
    let mut r = match execute(app.worker, user, h, req, &name).await {
        Ok(r) => r,
        Err(code) => match code.as_str() {
            "model_not_found" => error_at(&code, &name, "model"),
            "context_exceeded" => error_at(&code, &name, "max_tokens"),
            _ => error(&code, &name),
        },
    };
    r.headers_mut()
        .insert("x-request-id", name.parse().unwrap());
    r
}
fn usage(mut v: Value) -> Value {
    v["total_tokens"] = json!(
        v["prompt_tokens"].as_u64().unwrap_or(0) + v["completion_tokens"].as_u64().unwrap_or(0)
    );
    v
}
async fn execute(
    worker: Dispatcher,
    user: Principal,
    h: HeaderMap,
    req: Request,
    name: &str,
) -> Result<Response, String> {
    let classes = ["interactive", "normal", "background"];
    let own = serde_json::to_value(user.class).unwrap();
    let asked = h
        .get("x-request-priority")
        .map(|v| v.to_str().unwrap_or(""))
        .unwrap_or("interactive");
    let Some(asked) = classes.iter().position(|c| *c == asked) else {
        return Ok(error_at(BAD, name, "X-Request-Priority"));
    };
    let class = classes[asked.max(classes.iter().position(|c| own == *c).ok_or(BAD)?)];
    match worker.state().as_str() {
        "critical" => return Err("critical_pressure".into()),
        "draining" => return Err("draining".into()),
        "failed" => return Err("device_unavailable".into()),
        "ready" | "constrained" => (),
        _ => return Err("loading".into()),
    }
    let slot = worker
        .intake
        .clone()
        .try_acquire_owned()
        .map_err(|_| "intake_full")?;
    let bytes = axum::body::to_bytes(req.into_body(), worker.body_bytes)
        .await
        .map_err(|_| "body_too_large")?;
    let Strict(v) = serde_json::from_slice(&bytes).map_err(|_| BAD)?;
    let Some(model) = v["model"].as_str() else {
        return Ok(error_at(
            BAD,
            name,
            if v.is_object() { "model" } else { "" },
        ));
    };
    let worker = worker.select(model).ok_or("model_not_found")?;
    match worker.state().as_str() {
        "ready" | "constrained" => (),
        "critical" => return Err("critical_pressure".into()),
        _ => return Err("device_unavailable".into()),
    }
    let mut param = String::new();
    let (messages, n, sampling, stop, stream, include) = match validate_at(&v, &mut param) {
        Ok(input) => input,
        Err(code) => {
            let mut body = envelope(code, name);
            if !param.is_empty() {
                body["error"]["param"] = json!(param);
            }
            return Ok((StatusCode::BAD_REQUEST, Json(body)).into_response());
        }
    };
    let queue = h.get("x-queue-events").is_some_and(|v| v == "1");
    let id = unique();
    if !worker
        .registry
        .begin(&id, name, &user.client_id, model, class)
    {
        return Err("duplicate_request_id".into());
    }
    let mut rx = worker.route(Message::Submit {
        request_id: id.clone(),
        client_id: user.client_id,
        service_class: class.into(),
        messages,
        max_output_tokens: n.try_into().unwrap(),
        sampling,
        stop,
    });
    let guard = Guard(worker, id);
    let mut head = json!({"id":format!("chatcmpl-{name}"),"model":model,"created":SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs(),"object":if stream{"chat.completion.chunk"}else{"chat.completion"}});
    let mut slot = Some(slot);
    let mut first = None;
    if !queue || !stream {
        loop {
            match rx.recv().await.ok_or("device_unavailable")? {
                Message::Queued { .. } => {
                    slot.take();
                    continue;
                }
                Message::Failed { code, .. } => return Err(code),
                m => {
                    first = Some(m);
                    break;
                }
            }
        }
    }
    if first.is_some() {
        slot.take();
    }
    if !stream {
        let mut text = String::new();
        loop {
            let m = if let Some(m) = first.take() {
                m
            } else {
                rx.recv().await.ok_or("device_unavailable")?
            };
            match m {
                Message::Delta { text: t, .. } => text += &t,
                Message::Finished {
                    finish_reason,
                    usage: u,
                    ..
                } => {
                    head["choices"] = json!([{"index":0,"message":{"role":"assistant","content":text},"finish_reason":finish_reason,"logprobs":null}]);
                    head["usage"] = usage(u);
                    return Ok(Json(head).into_response());
                }
                Message::Failed { code, .. } => return Err(code),
                _ => (),
            }
        }
    }
    let name = name.to_owned();
    let stream = async_stream::stream! {
    let _guard=guard;
    let mut opened=false;
    let mut reminder=String::from(": queued\n\n");
    loop{
    let m=if let Some(m)=first.take(){Some(m)}else if queue&&!opened{
    match tokio::time::timeout(Duration::from_secs(5),rx.recv()).await{Ok(m)=>m,Err(_)=>{yield Ok::<String,std::convert::Infallible>(reminder.clone());continue}}
    }else{rx.recv().await};
    slot.take();
    let Some(m)=m else{yield Ok(format!("data: {}\n\n",envelope("device_unavailable",&name)));break};
    if let Message::Queued{reason,..}=m{
    if queue{if let Some(r)=reason{reminder=format!(": queued reason={r}\n\n")}yield Ok(reminder.clone());}continue
    }
    if let Message::Failed{code,..}=m{yield Ok(format!("data: {}\n\n",envelope(&code,&name)));break}
    let chunk=|delta:Value,reason:Value|{
    let mut frame=head.clone();frame["choices"]=json!([{"index":0,"delta":delta,"finish_reason":reason,"logprobs":null}]);
    if include{frame["usage"]=Value::Null}
    format!("data: {frame}\n\n")
    };
    if !opened{opened=true;yield Ok(chunk(json!({"role":"assistant","content":""}),Value::Null));}
    match m{
    Message::Delta{text,..}=>yield Ok(chunk(json!({"content":text}),Value::Null)),
    Message::Finished{finish_reason,usage:u,..}=>{
    yield Ok(chunk(json!({}),json!(finish_reason)));
    if include{head["choices"]=json!([]);head["usage"]=usage(u);yield Ok(format!("data: {head}\n\n"));}
    yield Ok("data: [DONE]\n\n".to_string());break
    }
    _=>()
    }
    }
    };
    Ok((
        [
            ("content-type", "text/event-stream"),
            ("cache-control", "no-cache"),
        ],
        Body::from_stream(stream),
    )
        .into_response())
}

#[test]
fn stalled_stream_is_bounded_and_disconnect_is_distinct() {
    let (tx, rx) = mpsc::channel(4);
    let used = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let sender = Tx {
        tx,
        used: used.clone(),
        max: 256,
    };
    let mut receiver = Rx { rx, used };
    sender.try_send(Message::Heartbeat).unwrap();
    sender.try_send(Message::Heartbeat).unwrap();
    assert!(sender.try_send(Message::Heartbeat).is_err());
    assert!(!sender.tx.is_closed());
    assert_eq!(sender.used.load(Ordering::Relaxed), 256);
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    assert!(matches!(
        rt.block_on(receiver.recv()),
        Some(Message::Heartbeat)
    ));
    sender.try_send(Message::Heartbeat).unwrap();
    drop(receiver);
    assert!(sender.try_send(Message::Heartbeat).is_err());
    assert!(sender.tx.is_closed());
}
