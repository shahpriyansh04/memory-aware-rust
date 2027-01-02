//! Local HTTP service. Only the loopback interface is ever bound.
use crate::{
    chat::{self, Dispatcher},
    operator,
    protocol::Message,
    security::{self, KeyStore},
};
use axum::{
    Json, Router,
    extract::{Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::get,
};
use serde_json::json;
use std::{io, time::Duration};
#[derive(Clone)]
pub struct App {
    pub worker: Dispatcher,
}
fn failure(status: StatusCode, code: &str) -> Response {
    (status,Json(json!({"error":{"code":code,"message":"Request unavailable","param":null,"type":"invalid_request_error"}}))).into_response()
}
async fn no_method() -> Response {
    failure(StatusCode::METHOD_NOT_ALLOWED, "invalid_request")
}
async fn ready(State(app): State<App>) -> Response {
    let state = app.worker.state();
    let code = match state.as_str() {
        "ready" | "constrained" => return Json(json!({"status":state})).into_response(),
        "critical" => "critical_pressure",
        "starting" | "loading" => "loading",
        "draining" => "draining",
        _ => "device_unavailable",
    };
    let mut res = failure(StatusCode::SERVICE_UNAVAILABLE, code);
    res.headers_mut()
        .insert("retry-after", "1".parse().unwrap());
    res
}
async fn identity(State(app): State<App>, req: Request, next: Next) -> Response {
    let id = req
        .headers()
        .get("x-request-id")
        .filter(|v| {
            (1..=64).contains(&v.as_bytes().len())
                && v.as_bytes()
                    .iter()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(b))
        })
        .cloned()
        .unwrap_or_else(|| {
            format!("req_{:032x}", rand::random::<u128>())
                .parse()
                .unwrap()
        });
    let mut response = next.run(req).await;
    let id = response
        .headers_mut()
        .entry("x-request-id")
        .or_insert(id)
        .clone();
    if response.status().is_client_error() || response.status().is_server_error() {
        let (mut parts, body) = response.into_parts();
        let bytes = axum::body::to_bytes(body, 65536).await.unwrap_or_default();
        let mut value=serde_json::from_slice::<serde_json::Value>(&bytes).unwrap_or_else(|_|json!({"error":{"code":"invalid_request","param":null,"message":"Request unavailable","type":"invalid_request_error"}}));
        app.worker
            .registry
            .metrics()
            .error(value["error"]["code"].as_str().unwrap_or("other"));
        value["request_id"] = json!(id.to_str().unwrap_or_default());
        parts.headers.remove("content-length");
        parts
            .headers
            .insert("content-type", "application/json".parse().unwrap());
        response = Response::from_parts(parts, axum::body::Body::from(value.to_string()));
    }
    response
}
pub fn router(app: App, keys: KeyStore, port: u16) -> Router {
    Router::new()
        .merge(chat::routes())
        .merge(operator::router())
        .merge(crate::observability::routes())
        .route(
            "/healthz",
            get(|| async { Json(json!({"status":"ok"})) }).head(no_method),
        )
        .route("/readyz", get(ready).head(no_method))
        .fallback(|| async { failure(StatusCode::NOT_FOUND, "invalid_request") })
        .method_not_allowed_fallback(no_method)
        .layer(middleware::from_fn_with_state(
            (keys, port),
            security::guard,
        ))
        .layer(middleware::from_fn_with_state(app.clone(), identity))
        .with_state(app)
}
pub async fn serve(
    keys: KeyStore,
    port: u16,
    loads: Vec<Message>,
    plan: chat::Allocation,
    grace: f64,
) -> io::Result<()> {
    keys.authenticate("startup").map_err(io::Error::other)?;
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("Port {port} on 127.0.0.1 is not available: {e}"),
            )
        })?;
    let port = listener.local_addr()?.port();
    let limits = loads.first().and_then(|m| {
        if let Message::Load { limits, .. } = m {
            Some(limits.clone())
        } else {
            None
        }
    });
    let worker = Dispatcher::fleet(std::env::current_exe()?, loads, plan);
    worker.registry.metrics().settings(port, limits.as_ref());
    let app = router(
        App {
            worker: worker.clone(),
        },
        keys.clone(),
        port,
    );
    eprintln!("Listening on http://127.0.0.1:{port}");
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    ctrlc::set_handler(move || {
        let _ = tx.send(());
    })
    .map_err(io::Error::other)?;
    let monitor = worker.clone();
    let shutdown = async move {
        loop {
            tokio::select! {
            _=rx.recv()=>break,
            _=tokio::time::sleep(Duration::from_millis(250))=>{
            if matches!(monitor.state().as_str(),"failed"|"stopped"){return}
            let revoked=monitor.clients().into_iter().filter(|c|!keys.is_active(c)).collect::<std::collections::BTreeSet<_>>();
            if !revoked.is_empty(){monitor.cancel_clients(&revoked);}
            }
            }
        }
        monitor.stop(grace);
        let deadline = tokio::time::Instant::now() + Duration::from_secs_f64(grace + 2.);
        while !matches!(monitor.state().as_str(), "stopped" | "failed") {
            tokio::select! {
            _=rx.recv()=>{monitor.stop(0.);break},
            _=tokio::time::sleep_until(deadline)=>break,
            _=tokio::time::sleep(Duration::from_millis(25))=>{}
            }
        }
    };
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await?;
    if worker.state() == "failed" {
        return Err(io::Error::other(worker.failure().unwrap_or_else(|| {
            "Worker failed. Check calibration and available memory.".into()
        })));
    }
    Ok(())
}
