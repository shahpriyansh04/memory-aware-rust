//! Export only bounded labels and numeric fields. Never serialize a request or raw report.
use crate::{app::App, security::Principal};
use axum::{
    Extension, Json, Router,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::get,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, LazyLock, Mutex},
    time::{Duration, Instant},
};

type Series = BTreeMap<String, f64>;
#[derive(Default)]
struct Data {
    report: Option<(Instant, Value)>,
    asked: Option<Instant>,
    fetching: bool,
    series: Series,
    decisions: BTreeMap<(String, String, String), u64>,
    errors: BTreeMap<String, u64>,
    recent: VecDeque<(Instant, String, String, String)>,
    restarts: BTreeMap<String, u64>,
    settings: Value,
}
#[derive(Default, Clone)]
pub struct Metrics(Arc<Mutex<Data>>);
fn bounded<'a>(s: &'a str, choices: &str) -> &'a str {
    if choices.split_whitespace().any(|c| c == s) {
        s
    } else {
        "other"
    }
}
fn class(s: &str) -> &str {
    bounded(s, "interactive normal background")
}
fn state(s: &Value) -> &str {
    bounded(
        s.as_str().unwrap_or(""),
        "starting loading ready constrained critical draining stopped restarting failed unavailable validating queued prefill decode paused completed rejected canceled expired",
    )
}
fn reason(s: Option<&str>) -> &str {
    static REASONS: LazyLock<Value> = LazyLock::new(crate::operator::reasons);
    match s {
        None => "none",
        Some(r) if REASONS.get(r).is_some() => r,
        _ => "other",
    }
}
fn add(series: &mut Series, key: String, n: f64) {
    *series.entry(key).or_default() += n
}
fn number(v: &Value) -> Option<f64> {
    v.as_f64()
        .filter(|x| (0.0..=9223372036854775808.).contains(x))
}
fn nums(v: &Value, names: &str) -> Value {
    let mut out = json!({});
    for k in names.split_whitespace() {
        if number(&v[k]).is_some() {
            out[k] = v[k].clone();
        }
    }
    out
}
impl Metrics {
    pub(crate) fn restarts(&self, model: &str, n: u64) {
        let mut d = self.0.lock().unwrap();
        if d.restarts.len() < 8 || d.restarts.contains_key(model) {
            d.restarts.insert(model.to_owned(), n);
        }
    }
    pub(crate) fn settings(&self, port: u16, limits: Option<&Value>) {
        if let Some(l) = limits {
            self.0.lock().unwrap().settings = json!({"port":port,"intake":nums(&l["intake"],"body_bytes waiting_bodies tokenization_jobs stream_events stream_bytes"),"service":{"limits":nums(l,"max_active max_groups queue_requests queue_requests_per_client queue_prompt_tokens max_padding_percent comfort_percent protect_after_bypasses reserve_prompt_tokens reserve_output_tokens chunk_tokens constrained_chunk_tokens")}});
        }
    }
    fn count(&self, key: &str, c: &str, n: u64) {
        add(
            &mut self.0.lock().unwrap().series,
            format!("engine_{key}_total{{class=\"{}\"}}", class(c)),
            n as f64,
        )
    }
    pub(crate) fn received(&self, c: &str) {
        self.count("requests_received", c, 1)
    }
    pub(crate) fn tokens(&self, c: &str, n: u64) {
        self.count("completion_tokens", c, n)
    }
    pub(crate) fn prompt(&self, c: &str, n: u64) {
        self.count("prompt_tokens", c, n)
    }
    pub(crate) fn error(&self, code: &str) {
        let code = bounded(
            code,
            "invalid_request invalid_key insufficient_scope model_not_found unsupported_field body_too_large duplicate_request_id request_not_found request_canceled queue_full queue_expired intake_full budget_exceeded context_exceeded critical_pressure loading draining device_unavailable engine_error invalid_state",
        );
        let mut d = self.0.lock().unwrap();
        *d.errors.entry(code.into()).or_default() += 1;
        add(
            &mut d.series,
            format!("engine_api_errors_total{{code=\"{code}\"}}"),
            1.,
        );
    }
    pub(crate) fn decision(&self, c: &str, outcome: &str, r: Option<&str>) {
        let c = class(c);
        let r = reason(r);
        let (key, extra) = match outcome {
            "waiting" => ("delayed", String::new()),
            "admitted" => ("admitted", String::new()),
            _ => ("ended", format!(",outcome=\"{outcome}\"")),
        };
        let mut d = self.0.lock().unwrap();
        *d.decisions
            .entry((c.into(), outcome.into(), r.into()))
            .or_default() += 1;
        d.recent
            .push_front((Instant::now(), c.into(), outcome.into(), r.into()));
        d.recent.truncate(100);
        add(
            &mut d.series,
            format!("engine_requests_{key}_total{{class=\"{c}\"{extra},reason=\"{r}\"}}"),
            1.,
        );
    }
    pub(crate) fn duration(&self, name: &str, c: &str, outcome: Option<&str>, seconds: f64) {
        let labels = format!(
            "class=\"{}\"{}",
            class(c),
            outcome.map_or_else(String::new, |o| format!(",outcome=\"{o}\""))
        );
        let mut d = self.0.lock().unwrap();
        let series = &mut d.series;
        let key = format!("engine_{name}_seconds");
        add(series, format!("{key}_count{{{labels}}}"), 1.);
        add(series, format!("{key}_sum{{{labels}}}"), seconds);
        for bound in [
            0.01,
            0.05,
            0.1,
            0.5,
            1.,
            2.,
            5.,
            10.,
            30.,
            60.,
            120.,
            600.,
            f64::INFINITY,
        ] {
            let label = if bound.is_infinite() {
                "+Inf".into()
            } else {
                bound.to_string()
            };
            add(
                series,
                format!("{key}_bucket{{{labels},le=\"{label}\"}}"),
                if seconds <= bound { 1. } else { 0. },
            );
        }
    }
    async fn status(&self, app: &App) -> Value {
        let current = app.worker.state();
        let silent = matches!(
            current.as_str(),
            "starting" | "loading" | "failed" | "stopped"
        );
        let fetch = {
            let mut d = self.0.lock().unwrap();
            if silent {
                d.report = None;
            }
            let due = !silent
                && !d.fetching
                && d.asked
                    .is_none_or(|t| t.elapsed() >= Duration::from_secs(1));
            if due {
                d.fetching = true;
                d.asked = Some(Instant::now());
            }
            due
        };
        if fetch {
            let worker = app.worker.clone();
            let m = self.clone();
            let job = tokio::spawn(async move {
                let start = Instant::now();
                let report = tokio::time::timeout(Duration::from_secs(30), worker.status()).await;
                let mut d = m.0.lock().unwrap();
                d.fetching = false;
                if let Ok(Ok(report)) = report {
                    d.report = Some((start, report));
                }
            });
            let _ = tokio::time::timeout(Duration::from_secs(1), job).await;
        }
        let d = self.0.lock().unwrap();
        if !silent
            && let Some((at, v)) = &d.report
            && at.elapsed() < Duration::from_secs(10)
        {
            let mut v = v.clone();
            v["report_age_s"] = json!(at.elapsed().as_secs_f64());
            v["state"] = json!(current);
            return v;
        }
        json!({"state":current})
    }
    pub fn export(&self, v: &Value, models: &[String]) -> (String, Value) {
        let d = self.0.lock().unwrap();
        let mut series = d.series.clone();
        let restarts = d.restarts.values().sum::<u64>();
        series.insert("engine_worker_restarts_total".into(), restarts as f64);
        let ready = v["pools"].is_array();
        series.insert("engine_status_available".into(), u8::from(ready) as f64);
        if ready {
            series.insert(
                "engine_status_age_seconds".into(),
                number(&v["report_age_s"]).unwrap_or(0.),
            );
        }
        let current = state(&v["state"]);
        let pressure = bounded(
            v["pressure"].as_str().unwrap_or(""),
            "normal constrained critical unknown",
        );
        let source = bounded(
            v["pressure_source"].as_str().unwrap_or(""),
            "native estimated",
        );
        for (metric, label, choice, options) in [
            (
                "worker_state",
                "state",
                current,
                "starting loading ready constrained critical draining stopped restarting failed unavailable other",
            ),
            (
                "pressure",
                "level",
                pressure,
                "normal constrained critical unknown other",
            ),
            (
                "pressure_source",
                "source",
                source,
                "native estimated other",
            ),
        ] {
            for option in options.split_whitespace() {
                series.insert(
                    format!("engine_{metric}{{{label}=\"{option}\"}}"),
                    u8::from(choice == option) as f64,
                );
            }
        }
        for (i, model) in models.iter().take(8).enumerate() {
            let name = if model.len() <= 64
                && model
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
            {
                model
            } else {
                "other"
            };
            let s = if models.len() == 1 {
                current
            } else {
                state(&v["workers"][i]["state"])
            };
            add(
                &mut series,
                format!("engine_model_state{{model=\"{name}\",state=\"{s}\"}}"),
                1.,
            );
        }
        let mut missing = vec![];
        for s in v["missing_sensors"].as_array().into_iter().flatten() {
            let sensor = bounded(
                s.as_str().unwrap_or(""),
                "available_memory process_memory pressure worker_status",
            );
            series.insert(format!("engine_sensor_missing{{sensor=\"{sensor}\"}}"), 1.);
            missing.push(sensor);
        }
        let mut pools = vec![];
        let mut labels = BTreeMap::new();
        let mut counts = BTreeMap::new();
        for p in v["pools"].as_array().into_iter().flatten().take(16) {
            let kind = bounded(
                p["kind"].as_str().unwrap_or(""),
                "unified host device cells",
            );
            let n = counts.entry(kind).or_insert(0);
            *n += 1;
            let kind = match *n {
                _ if kind == "other" => "other".to_string(),
                1 => kind.to_string(),
                2..=4 => format!("{kind}_{n}"),
                _ => "other".to_string(),
            };
            if let Some(id) = p["id"].as_str() {
                labels.insert(id, kind.clone());
            }
            let mut item = nums(
                p,
                "total budget baseline in_use reserved available projected_peak",
            );
            for (k, val) in item.as_object().unwrap() {
                let label = if k == "in_use" { "used" } else { k };
                add(
                    &mut series,
                    format!("engine_pool_{label}_bytes{{pool=\"{kind}\"}}"),
                    number(val).unwrap(),
                );
            }
            item["pool"] = json!(kind);
            pools.push(item);
        }
        let mut requests = vec![];
        for c in ["normal", "interactive", "background", "other"] {
            for name in ["requests_received", "prompt_tokens", "completion_tokens"] {
                series
                    .entry(format!("engine_{name}_total{{class=\"{c}\"}}"))
                    .or_default();
            }
            for name in ["queued", "prefill", "decode", "paused"] {
                series
                    .entry(format!("engine_requests{{class=\"{c}\",state=\"{name}\"}}"))
                    .or_default();
            }
            for name in ["yes", "no"] {
                series
                    .entry(format!("engine_groups{{class=\"{c}\",paused=\"{name}\"}}"))
                    .or_default();
            }
            for name in ["rows", "padding_percent"] {
                series
                    .entry(format!("engine_{name}{{class=\"{c}\"}}"))
                    .or_default();
            }
        }
        for r in v["requests"].as_array().into_iter().flatten() {
            let c = class(r["service_class"].as_str().unwrap_or(""));
            let s = state(&r["state"]);
            add(
                &mut series,
                format!("engine_requests{{class=\"{c}\",state=\"{s}\"}}"),
                1.,
            );
            if s == "queued"
                && let Some(projected) = r["projected"].as_object()
            {
                for (id, size) in projected {
                    let kind = labels.get(id.as_str()).map_or("other", String::as_str);
                    let peak = series
                        .entry(format!("engine_pool_waiting_peak_bytes{{pool=\"{kind}\"}}"))
                        .or_default();
                    *peak = peak.max(number(size).unwrap_or_default());
                }
            }
            if requests.len() < 100 {
                let mut item = nums(r, "prompt_tokens generated_tokens max_output_tokens");
                item["state"] = json!(s);
                item["class"] = json!(c);
                item["reason"] = json!(reason(r["reason"].as_str()));
                requests.push(item);
            }
        }
        let mut groups = vec![];

        for g in v["groups"].as_array().into_iter().flatten() {
            let c = class(g["service_class"].as_str().unwrap_or(""));
            let paused = g["paused"] == true;
            let rows = g["request_ids"].as_array().map_or(0, Vec::len);
            let pct = number(&g["padding_percent"]);
            add(
                &mut series,
                format!(
                    "engine_groups{{class=\"{c}\",paused=\"{}\"}}",
                    if paused { "yes" } else { "no" }
                ),
                1.,
            );
            add(
                &mut series,
                format!("engine_rows{{class=\"{c}\"}}"),
                rows as f64,
            );
            if let Some(p) = pct {
                let entry = series
                    .entry(format!("engine_padding_percent{{class=\"{c}\"}}"))
                    .or_default();
                *entry = entry.max(p);
            }
            if groups.len() < 100 {
                groups.push(json!({"class":c,"paused":paused,"rows":rows,"padding_percent":pct}));
            }
        }
        let mut decisions = json!({"started":[],"waiting":[],"ended":[],"recent":[]});
        for ((c, o, r), n) in &d.decisions {
            let key = match o.as_str() {
                "waiting" => "waiting",
                "admitted" => "started",
                _ => "ended",
            };
            decisions[key]
                .as_array_mut()
                .unwrap()
                .push(json!({"class":c,"outcome":o,"reason":r,"count":n}));
        }
        decisions["recent"]=json!(d.recent.iter().map(|(at,c,o,r)|json!({"age_s":at.elapsed().as_secs_f64(),"class":c,"what":o,"reason":r})).collect::<Vec<_>>());
        let errors = d
            .errors
            .iter()
            .map(|(k, n)| json!({"code":k,"count":n}))
            .collect::<Vec<_>>();
        let unavailable: Vec<_> = [
            (d.settings.is_null(), "service settings"),
            (!ready, "worker status"),
        ]
        .into_iter()
        .filter_map(|(missing, k)| missing.then_some(k))
        .collect();
        let doc = json!({"format":1,"versions":{"engine":env!("CARGO_PKG_VERSION")},"machine":{"system":std::env::consts::OS,"architecture":std::env::consts::ARCH,"memory":crate::platform::physical_bytes()},"settings":d.settings,"not_available":unavailable,"left_out":["credentials","identifiers","prompts and replies","paths and aliases"],"worker":{"state":current,"restarts":restarts,"models":models.len()},"status":{"pressure":pressure,"pressure_source":source,"missing_sensors":missing,"pools":pools,"requests":requests,"groups":groups},"decisions":decisions,"errors":{"answered":errors}});
        (
            series
                .into_iter()
                .map(|(k, v)| format!("{k} {v}\n"))
                .collect(),
            doc,
        )
    }
}
async fn serve(app: App, p: Principal, diagnostics: bool) -> Response {
    if !p.operator {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"error":{"code":"insufficient_scope"}})),
        )
            .into_response();
    }
    let report = app.worker.registry.metrics().status(&app).await;
    let (text, doc) = app
        .worker
        .registry
        .metrics()
        .export(&report, &app.worker.models());
    let mut response = if diagnostics {
        Json(doc).into_response()
    } else {
        (
            [("content-type", "text/plain; version=0.0.4; charset=utf-8")],
            text,
        )
            .into_response()
    };
    response
        .headers_mut()
        .insert("cache-control", "no-store".parse().unwrap());
    response
}
pub fn routes() -> Router<App> {
    Router::new()
        .route(
            "/metrics",
            get(|State(app): State<App>, Extension(p): Extension<Principal>| serve(app, p, false)),
        )
        .route(
            "/api/diagnostics",
            get(|State(app): State<App>, Extension(p): Extension<Principal>| serve(app, p, true)),
        )
}
