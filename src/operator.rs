//! Request history contains counters and monotonic timestamps only.
use crate::{app::App, protocol::Message, security::Principal};
use axum::{
    Extension, Json, Router,
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::get,
};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
    time::Instant,
};

pub fn reasons() -> Value {
    json!({
        "admitted_join":"Joined a running group with room for this request.",
        "admitted_new_group":"Started in a new group.",
        "wait_memory":"Waiting for memory to be released. A shorter reply limit can reduce the space needed.",
        "wait_interactive_reserve":"Memory is being held for interactive requests.",
        "wait_group_slot":"Waiting for a group to finish.",
        "wait_row_slot":"All request slots are in use.",
        "wait_padding":"Joining now would waste too much memory on padding.",
        "wait_pressure":"Waiting for memory pressure to ease.",
        "wait_protected_request":"An older request has priority.",
        "wait_exclusive":"Requires an idle engine and may expire if interactive work continues.",
        "reject_context":"Prompt and reply exceed the model context.",
        "reject_budget":"The request exceeds the memory budget even when running alone.",
        "reject_queue_full":"The queue is full. Try again later.",
        "expired":"The request waited too long.",
        "canceled_client":"The client stopped this request.",
        "canceled_operator":"An operator stopped this request.",
        "canceled_pressure":"Stopped to free memory under pressure.",
        "canceled_slow_consumer":"The reply was not read quickly enough.",
        "canceled_shutdown":"The service is shutting down.",
        "failed_device":"The model device failed.",
        "failed_worker":"The worker stopped unexpectedly."
    })
}

struct Record {
    internal: String,
    public: String,
    client: String,
    model: String,
    class: String,
    state: &'static str,
    reason: Option<String>,
    prompt: Option<u64>,
    tokens: u64,
    start: Instant,
    queued: Option<Instant>,
    admitted: Option<Instant>,
    first: Option<Instant>,
    end: Option<Instant>,
}

fn seconds(a: Instant, b: Instant) -> f64 {
    (b.saturating_duration_since(a).as_secs_f64() * 1000.).round() / 1000.
}
impl Record {
    fn view(&self, operator: bool, now: Instant, labels: &Value) -> Value {
        let end = self.end.unwrap_or(now);
        json!({"id":if operator{&self.internal}else{&self.public},"public_id":self.public,"client_id":self.client,"model":self.model,"service_class":self.class,"state":self.state,"reason":self.reason,"reason_text":self.reason.as_ref().map(|s|&labels[s]),"prompt_tokens":self.prompt,"completion_tokens":self.tokens,"timings":{
        "queue_wait_s":self.queued.map(|t|seconds(t,self.admitted.unwrap_or(end))),
        "prefill_s":self.admitted.zip(self.first).map(|(a,b)|seconds(a,b)),
        "time_to_first_text_s":self.first.map(|t|seconds(self.start,t)),
        "total_s":seconds(self.start,end)}})
    }
}
#[derive(Default)]
struct Book {
    metrics: crate::observability::Metrics,
    records: VecDeque<Record>,
    decisions: VecDeque<(Instant, Value)>,
}
impl Book {
    fn purge(&mut self, now: Instant) {
        let mut ends: HashMap<&str, Vec<(Instant, usize)>> = HashMap::new();
        for (i, r) in self.records.iter().enumerate() {
            if let Some(t) = r.end {
                ends.entry(&r.client).or_default().push((t, i));
            }
        }
        let mut remove = vec![false; self.records.len()];
        for entries in ends.values_mut() {
            entries.sort_unstable_by_key(|&(t, i)| (std::cmp::Reverse(t), i));
            for (rank, &(time, index)) in entries.iter().enumerate() {
                remove[index] =
                    rank >= 200 || now.saturating_duration_since(time).as_secs() >= 3600;
            }
        }
        let mut flags = remove.into_iter();
        self.records.retain(|_| !flags.next().unwrap());
    }
}
#[derive(Clone, Default)]
pub struct Registry(Arc<Mutex<Book>>);
impl Registry {
    pub fn metrics(&self) -> crate::observability::Metrics {
        self.0.lock().unwrap().metrics.clone()
    }
    pub fn restarts(&self, model: &str, count: u64) {
        if count > 0 {
            self.0.lock().unwrap().metrics.restarts(model, count)
        }
    }
    pub fn begin(
        &self,
        internal: &str,
        public: &str,
        client: &str,
        model: &str,
        class: &str,
    ) -> bool {
        let mut book = self.0.lock().unwrap();
        let now = Instant::now();
        book.purge(now);
        if book
            .records
            .iter()
            .any(|r| r.internal == internal || (r.client == client && r.public == public))
        {
            return false;
        }
        book.metrics.received(class);
        book.records.push_front(Record {
            internal: internal.into(),
            public: public.into(),
            client: client.into(),
            model: model.into(),
            class: class.into(),
            state: "validating",
            reason: None,
            prompt: None,
            tokens: 0,
            start: now,
            queued: None,
            admitted: None,
            first: None,
            end: None,
        });
        true
    }
    pub fn event(&self, msg: &Message) {
        self.event_at(msg, Instant::now());
    }
    fn event_at(&self, msg: &Message, now: Instant) {
        use Message::*;
        let id = match msg {
            Queued { request_id, .. }
            | Admitted { request_id, .. }
            | Delta { request_id, .. }
            | Failed { request_id, .. }
            | Finished { request_id, .. } => request_id,
            _ => return,
        };
        let mut book = self.0.lock().unwrap();
        let Book {
            metrics, records, ..
        } = &mut *book;
        let Some(r) = records
            .iter_mut()
            .find(|r| r.internal == *id && r.end.is_none())
        else {
            return;
        };
        let old = r.reason.clone();
        let prior_tokens = r.tokens;
        let first = r.first;
        let admitted = r.admitted;
        match msg {
            Queued {
                prompt_tokens,
                reason,
                ..
            } => {
                r.state = "queued";
                r.queued.get_or_insert(now);
                r.prompt = Some(*prompt_tokens);
                r.reason = reason.clone();
            }
            Admitted {
                prompt_tokens,
                reason,
                ..
            } => {
                r.state = "prefill";
                r.admitted.get_or_insert(now);
                r.prompt = Some(*prompt_tokens);
                r.reason = Some(reason.clone());
            }
            Delta {
                text,
                completion_tokens,
                ..
            } => {
                r.state = "decode";
                r.tokens = *completion_tokens;
                if !text.is_empty() {
                    r.first.get_or_insert(now);
                }
            }
            Finished { usage, .. } => {
                r.state = "completed";
                r.tokens = usage["completion_tokens"].as_u64().unwrap_or(r.tokens);
                r.prompt = usage["prompt_tokens"].as_u64().or(r.prompt);
                r.end = Some(now);
            }
            Failed { reason, code, .. } => {
                r.reason = reason.clone();
                let cause = reason.as_deref().unwrap_or(code);
                r.state = if cause.starts_with("canceled") || cause == "request_canceled" {
                    "canceled"
                } else if matches!(cause, "expired" | "queue_expired") {
                    "expired"
                } else if cause.starts_with("reject")
                    || r.admitted.is_none()
                        && !cause.starts_with("failed")
                        && !matches!(cause, "device_unavailable" | "engine_error")
                {
                    "rejected"
                } else {
                    "failed"
                };
                r.end = Some(now);
            }
            _ => return,
        }
        if r.tokens > prior_tokens {
            metrics.tokens(&r.class, r.tokens - prior_tokens);
        }
        if first.is_none() && r.first.is_some() {
            metrics.duration("first_text", &r.class, None, seconds(r.start, now));
        }
        if r.reason != old && r.state == "queued" && r.reason.is_some() {
            metrics.decision(&r.class, "waiting", r.reason.as_deref());
        }
        if admitted.is_none() && r.admitted.is_some() {
            metrics.decision(&r.class, "admitted", r.reason.as_deref());
            metrics.prompt(&r.class, r.prompt.unwrap_or_default());
            if let Some(t) = r.queued {
                metrics.duration("queue_wait", &r.class, Some("admitted"), seconds(t, now));
            }
        }
        if r.end.is_some() {
            if r.state == "completed" {
                metrics.duration("completion", &r.class, None, seconds(r.start, now));
            }
            if admitted.is_none()
                && let Some(t) = r.queued
            {
                metrics.duration("queue_wait", &r.class, Some("ended"), seconds(t, now));
            }
            metrics.decision(
                &r.class,
                r.state,
                if r.state == "completed" {
                    None
                } else {
                    r.reason.as_deref()
                },
            );
        }
        if r.reason != old && r.reason.is_some() {
            let note =
                json!({"request_id":id,"client_id":r.client,"state":r.state,"reason":r.reason});
            book.decisions.push_front((now, note));
            book.decisions.truncate(100);
        }
    }
    pub fn list(&self, client: &str, operator: bool) -> Vec<Value> {
        let now = Instant::now();
        let labels = reasons();
        let mut book = self.0.lock().unwrap();
        book.purge(now);
        book.records
            .iter()
            .filter(|r| operator || r.client == client)
            .map(|r| r.view(operator, now, &labels))
            .collect()
    }
    fn lookup(&self, p: &Principal, id: &str) -> Option<(String, Value, bool)> {
        let mut book = self.0.lock().unwrap();
        let now = Instant::now();
        book.purge(now);
        book.records
            .iter()
            .find(|r| {
                if p.operator {
                    r.internal == id
                } else {
                    r.client == p.client_id && r.public == id
                }
            })
            .map(|r| {
                (
                    r.internal.clone(),
                    r.view(p.operator, now, &reasons()),
                    r.end.is_some(),
                )
            })
    }
    fn enrich(&self, v: &mut Value) {
        let now = Instant::now();
        let book = self.0.lock().unwrap();
        let mut queue = vec![];
        let mut total = 0u64;
        let mut counts = json!({"interactive":0,"normal":0,"background":0});
        for r in v["requests"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|r| r["state"] == "queued")
        {
            let mut row = r.clone();
            let c = r["service_class"].as_str().unwrap_or("normal");
            counts[c] = json!(counts[c].as_u64().unwrap_or_default() + 1);
            total = total.saturating_add(r["prompt_tokens"].as_u64().unwrap_or_default());
            let queued = book
                .records
                .iter()
                .find(|a| a.internal == r["id"])
                .and_then(|a| a.queued);
            row["queue_wait_s"] = json!(queued.map(|t| seconds(t, now)));
            queue.push(row);
        }
        v["queue"] = json!({"waiting":queue.len(),"waiting_by_class":counts,"waiting_prompt_tokens":total,"requests":queue});
        v["decisions"] = json!(
            book.decisions
                .iter()
                .map(|(t, d)| {
                    let mut d = d.clone();
                    d["age_s"] = json!(seconds(*t, now));
                    d
                })
                .collect::<Vec<_>>()
        );
        v["reasons"] = reasons();
        if v.get("report_age_s").is_none() {
            v["report_age_s"] = if v["pools"].as_array().is_some_and(|p| !p.is_empty()) {
                json!(0.0)
            } else {
                Value::Null
            };
        }
    }
}
fn error(status: StatusCode, code: &str) -> Response {
    (status,Json(json!({"error":{"type":"invalid_request_error","code":code,"message":code.replace('_'," "),"param":null},"request_id":null,"retryable":status.is_server_error()}))).into_response()
}
async fn list(State(a): State<App>, Extension(p): Extension<Principal>) -> Json<Value> {
    Json(json!({"requests":a.worker.registry.list(&p.client_id,p.operator)}))
}
async fn one(
    State(a): State<App>,
    Extension(p): Extension<Principal>,
    Path(id): Path<String>,
    method: axum::http::Method,
) -> Response {
    let Some((internal, v, done)) = a.worker.registry.lookup(&p, &id) else {
        return error(StatusCode::NOT_FOUND, "request_not_found");
    };
    if method == axum::http::Method::DELETE && !done {
        let reason = if p.operator {
            "canceled_operator"
        } else {
            "canceled_client"
        };
        if a.worker
            .send(Message::Cancel {
                request_id: internal,
                reason: Some(reason.into()),
            })
            .is_err()
        {
            return error(StatusCode::SERVICE_UNAVAILABLE, "device_unavailable");
        }
        return (StatusCode::ACCEPTED, Json(v)).into_response();
    }
    Json(v).into_response()
}
async fn status(State(a): State<App>, Extension(p): Extension<Principal>) -> Response {
    if !p.operator {
        return error(StatusCode::FORBIDDEN, "insufficient_scope");
    }
    let mut v = match a.worker.status().await {
        Ok(v) if v.is_object() => v,
        _ => {
            json!({"state":a.worker.state(),"report_age_s":null,"requests":[],"pools":[],"groups":[],"pressure":"unknown","missing_sensors":[]})
        }
    };
    a.worker.registry.enrich(&mut v);
    Json(v).into_response()
}
fn asset(mime: &'static str, body: &'static str) -> Response {
    ([("content-type",mime),("cache-control","no-store"),("x-content-type-options","nosniff"),("referrer-policy","no-referrer"),("content-security-policy","default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; require-trusted-types-for 'script'; trusted-types 'none'")],body).into_response()
}
pub fn router() -> Router<App> {
    Router::new()
        .route("/api/status", get(status))
        .route("/api/requests", get(list))
        .route(
            "/api/requests/{id}",
            get(one).delete(one).patch(change_class),
        )
        .route("/api/groups/{id}/{action}", axum::routing::post(group))
        .route("/api/settings", axum::routing::put(settings))
        .route(
            "/",
            get(|| async { asset("text/html; charset=utf-8", include_str!("ui/index.html")) }),
        )
        .route(
            "/ui/style.css",
            get(|| async { asset("text/css", include_str!("ui/style.css")) }),
        )
        .route(
            "/ui/app.js",
            get(|| async { asset("text/javascript", include_str!("ui/app.js")) }),
        )
}
fn control_error(code: &str, param: Option<&str>, mut details: Value) -> Response {
    let status = match code {
        "invalid_request" | "unsupported_field" => StatusCode::BAD_REQUEST,
        "body_too_large" => StatusCode::PAYLOAD_TOO_LARGE,
        "request_not_found" | "group_not_found" => StatusCode::NOT_FOUND,
        "device_unavailable" | "loading" | "draining" => StatusCode::SERVICE_UNAVAILABLE,
        "insufficient_scope" => StatusCode::FORBIDDEN,
        _ => StatusCode::CONFLICT,
    };
    let message = details
        .as_object_mut()
        .and_then(|o| o.remove("message"))
        .unwrap_or_else(|| json!(code.replace('_', " ")));
    let mut body = json!({"error":{"type":"invalid_request_error","code":code,"param":param,"message":message},"retryable":status.is_server_error()});
    if details.is_object() {
        body["details"] = details
    }
    (status, Json(body)).into_response()
}
fn refused(code: &str) -> Response {
    control_error(code, None, Value::Null)
}
fn invalid(field: &str) -> Response {
    control_error("invalid_request", Some(field), Value::Null)
}
fn unavailable(a: &App) -> Option<Response> {
    match a.worker.state().as_str() {
        "loading" | "starting" => Some(refused("loading")),
        "failed" | "stopped" => Some(refused("device_unavailable")),
        _ => None,
    }
}
async fn read_control(body: axum::body::Body, fields: &[&str]) -> Result<Value, Response> {
    let raw = axum::body::to_bytes(body, 16 * 1024)
        .await
        .map_err(|_| refused("body_too_large"))?;
    let value: Value = serde_json::from_slice(&raw).map_err(|_| refused("invalid_request"))?;
    let object = value
        .as_object()
        .ok_or_else(|| refused("invalid_request"))?;
    if let Some(name) = object.keys().find(|name| !fields.contains(&name.as_str())) {
        let field: String = name.chars().take(64).collect();
        return Err(control_error(
            "unsupported_field",
            Some(&field),
            Value::Null,
        ));
    }
    Ok(value)
}
fn decimal(text: &str) -> Option<u64> {
    if !(1..=15).contains(&text.len()) || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}
fn version(headers: &axum::http::HeaderMap) -> Option<u64> {
    let mut values = headers.get_all("if-match").iter();
    let raw = values.next()?.to_str().ok()?.trim();
    if values.next().is_some() {
        return None;
    }
    decimal(if let Some(v) = raw.strip_prefix('"') {
        v.strip_suffix('"')?
    } else {
        raw
    })
}
async fn change_class(
    State(a): State<App>,
    Extension(p): Extension<Principal>,
    Path(id): Path<String>,
    body: axum::body::Body,
) -> Response {
    if !p.operator {
        return refused("insufficient_scope");
    }
    let input = match read_control(body, &["service_class"]).await {
        Ok(v) => v,
        Err(r) => return r,
    };
    let Some(class @ ("interactive" | "normal" | "background")) = input["service_class"].as_str()
    else {
        return invalid("service_class");
    };
    let Some((request_id, v, done)) = a.worker.registry.lookup(&p, &id) else {
        return refused("request_not_found");
    };
    if done {
        return refused("invalid_state");
    }
    if let Some(r) = unavailable(&a) {
        return r;
    }
    let Some(w) = a.worker.select(v["model"].as_str().unwrap_or("")) else {
        return refused("request_not_found");
    };
    let command = Message::SetClass {
        call_id: crate::chat::unique(),
        request_id: request_id.clone(),
        service_class: class.into(),
    };
    if let Err(e) = w.checked(command).await {
        return refused(&e);
    }
    let mut book = w.registry.0.lock().unwrap();
    if let Some(r) = book.records.iter_mut().find(|r| r.internal == request_id) {
        class.clone_into(&mut r.class)
    }
    Json(json!({"id":id,"service_class":class})).into_response()
}
async fn group(
    State(a): State<App>,
    Extension(p): Extension<Principal>,
    Path((id, action)): Path<(String, String)>,
    h: axum::http::HeaderMap,
) -> Response {
    if !p.operator {
        return refused("insufficient_scope");
    }
    let pause = match action.as_str() {
        "pause" => true,
        "resume" => false,
        _ => return error(StatusCode::NOT_FOUND, "invalid_request"),
    };
    let Some(id) = decimal(&id) else {
        return refused("request_not_found");
    };
    let Some(version) = version(&h) else {
        return invalid("If-Match");
    };
    if let Some(r) = unavailable(&a) {
        return r;
    }
    match a.worker.group_action(id, version, pause).await {
        Ok(()) => Json(json!({"id":id,"paused":pause})).into_response(),
        Err(e) => refused(&e),
    }
}
async fn settings(
    State(a): State<App>,
    Extension(p): Extension<Principal>,
    body: axum::body::Body,
) -> Response {
    if !p.operator {
        return refused("insufficient_scope");
    }
    let input = match read_control(body, &["mode", "generation", "budget_mib"]).await {
        Ok(v) => v,
        Err(r) => return r,
    };
    let apply = match input["mode"].as_str() {
        Some("apply") => true,
        Some("preview") => false,
        _ => return invalid("mode"),
    };
    let Some(generation) = input["generation"].as_u64() else {
        return invalid("generation");
    };
    let Some(pools) = input["budget_mib"].as_object() else {
        return invalid("budget_mib");
    };
    for (pool, size) in pools {
        let field: String = format!("budget_mib.{pool}").chars().take(64).collect();
        let Some(mib) = size.as_u64().filter(|v| (1..=1 << 40).contains(v)) else {
            return invalid(&field);
        };
        if mib < 1024 {
            return control_error(
                "invalid_request",
                Some(&field),
                json!({"message":"A budget must be at least 1,024 MiB."}),
            );
        }
        if pool != "unified" {
            return invalid(&field);
        }
    }
    let Some(mib) = input["budget_mib"]["unified"].as_u64() else {
        return invalid("budget_mib");
    };
    if let Some(r) = unavailable(&a) {
        return r;
    }
    match a
        .worker
        .detailed_budget(generation, mib * crate::memory::MIB, apply)
        .await
    {
        Ok(v) => Json(v).into_response(),
        Err((code, details)) => control_error(&code, None, details),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn phase_timings() {
        use std::time::Duration;
        let r = Registry::default();
        r.begin("i", "p", "c", "m", "normal");
        let t = r.0.lock().unwrap().records[0].start;
        r.event_at(
            &Message::Queued {
                request_id: "i".into(),
                prompt_tokens: 2,
                reason: None,
            },
            t + Duration::from_millis(20),
        );
        r.event_at(
            &Message::Admitted {
                request_id: "i".into(),
                prompt_tokens: 2,
                reason: "admitted_join".into(),
            },
            t + Duration::from_millis(2520),
        );
        r.event_at(
            &Message::Delta {
                request_id: "i".into(),
                text: "sensitive".into(),
                completion_tokens: 1,
            },
            t + Duration::from_millis(2700),
        );
        r.event_at(
            &Message::Finished {
                request_id: "i".into(),
                finish_reason: "length".into(),
                usage: json!({}),
            },
            t + Duration::from_secs(3),
        );
        let v = &r.list("c", false)[0];
        assert_eq!(
            v["timings"],
            json!({"queue_wait_s":2.5,"prefill_s":0.18,"time_to_first_text_s":2.7,"total_s":3.0})
        );
        assert!(!v.to_string().contains("sensitive"));
    }
}
