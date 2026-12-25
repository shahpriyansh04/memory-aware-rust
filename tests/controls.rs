//! Authenticate at the HTTP boundary and exercise a real supervised fake worker.
use axum::{
    Router,
    body::{Body, to_bytes},
    http::Request,
};
use memory_aware::{
    app::{self, App},
    chat::{Allocation, Dispatcher},
    memory::MIB,
    policy::Class,
    protocol::{Message, Model},
    security::KeyStore,
};
use serde_json::{Value, json};
use std::{path::PathBuf, time::Duration};
use tower::ServiceExt;

struct Service {
    router: Router,
    worker: Dispatcher,
    home: PathBuf,
    admin: String,
    client: String,
}
impl Drop for Service {
    fn drop(&mut self) {
        self.worker.stop(0.);
        let _ = std::fs::remove_dir_all(&self.home);
    }
}
impl Service {
    async fn start() -> Self {
        let home = std::env::temp_dir().join(format!("controls-{:032x}", rand::random::<u128>()));
        let keys = KeyStore::new(&home);
        let admin = keys.admin(false).unwrap();
        let client = keys.create("review", Class::Background).unwrap();
        let plan = Allocation {
            minimum: vec![1664 * MIB],
            weights: vec![1],
            total: 8000 * MIB,
            simulated: true,
            gpu_host: None,
            generation: 1,
        };
        let load = Message::Load {
            model: Model {
                alias: "fake".into(),
                path: "fake".into(),
                backend: "fake".into(),
                revision: "0".into(),
            },
            budgets: Some([("unified".into(), plan.total)].into()),
            limits: json!({"max_active":1,"max_groups":1}),
            victim_order: 0,
        };
        let worker = Dispatcher::fleet(env!("CARGO_BIN_EXE_memory-aware").into(), vec![load], plan);
        let router = app::router(
            App {
                worker: worker.clone(),
            },
            keys,
            9000,
        );
        let s = Self {
            router,
            worker,
            home,
            admin,
            client,
        };
        tokio::time::timeout(Duration::from_secs(30), async {
            while s.worker.select("fake").unwrap().state() != "ready" {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();
        s
    }
    async fn call(
        &self,
        key: &str,
        method: &str,
        path: &str,
        body: impl Into<Body>,
        versions: &[&str],
    ) -> (u16, Value) {
        let mut req = Request::builder()
            .uri(path)
            .method(method)
            .header("host", "127.0.0.1:9000")
            .header("authorization", format!("Bearer {key}"))
            .header("content-type", "application/json");
        for v in versions {
            req = req.header("if-match", *v)
        }
        let res = self
            .router
            .clone()
            .oneshot(req.body(body.into()).unwrap())
            .await
            .unwrap();
        let status = res.status().as_u16();
        let bytes = to_bytes(res.into_body(), 1024 * 1024).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }
    async fn status(&self) -> Value {
        let (code, v) = self.call(&self.admin, "GET", "/api/status", "", &[]).await;
        assert_eq!(code, 200);
        v
    }
    async fn settings(&self, mode: &str, generation: u64, size: u64) -> (u16, Value) {
        let body = json!({"mode":mode,"generation":generation,"budget_mib":{"unified":size}});
        self.call(&self.admin, "PUT", "/api/settings", body.to_string(), &[])
            .await
    }
    async fn submit(&self, name: &str) -> tokio::task::JoinHandle<()> {
        let req=Request::post("/v1/chat/completions").header("host","127.0.0.1:9000").header("authorization",format!("Bearer {}",self.client)).header("x-request-id",name).header("x-queue-events","1").header("content-type","application/json").body(Body::from(json!({"model":"fake","messages":[{"role":"user","content":"a".repeat(7000)}],"max_tokens":4096,"stream":true}).to_string())).unwrap();
        let res = self.router.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), 200);
        tokio::spawn(async move {
            let _ = to_bytes(res.into_body(), 8 << 20).await;
        })
    }
    async fn wait_for(&self, check: impl Fn(&Value) -> bool) -> Value {
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let v = self.status().await;
                if check(&v) {
                    return v;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap()
    }
}

#[tokio::test]
async fn controls_require_operator_and_validate_body_and_version() {
    let s = Service::start().await;
    for (method, path) in [
        ("PATCH", "/api/requests/ghost"),
        ("POST", "/api/groups/1/pause"),
        ("POST", "/api/groups/1/resume"),
        ("PUT", "/api/settings"),
    ] {
        let (code, v) = s.call(&s.client, method, path, "{}", &["1"]).await;
        assert_eq!(code, 403);
        assert_eq!(v["error"]["code"], "insufficient_scope");
        assert_eq!(s.call("wrong", method, path, "{}", &["1"]).await.0, 401);
    }
    for h in [
        &[][..],
        &[""],
        &["*"],
        &["abc"],
        &["\"1\", \"2\""],
        &["W/\"1\""],
        &["-1"],
        &["\"1"],
        &["1", "2"],
    ] {
        let (code, v) = s.call(&s.admin, "POST", "/api/groups/1/pause", "", h).await;
        assert_eq!(code, 400, "{h:?}");
        assert_eq!(v["error"]["param"], "If-Match");
    }
    let path = "/api/settings";
    for (body, field) in [
        (json!({"generation":1,"budget_mib":{}}), "mode"),
        (json!({"mode":"preview","generation":"1"}), "generation"),
        (
            json!({"mode":"preview","generation":1,"budget_mib":{"unified":true}}),
            "budget_mib.unified",
        ),
        (
            json!({"mode":"apply","generation":1,"budget_mib":{"unified":1.5}}),
            "budget_mib.unified",
        ),
        (json!({"extra":1}), "extra"),
    ] {
        let (code, v) = s.call(&s.admin, "PUT", path, body.to_string(), &[]).await;
        assert_eq!(code, 400);
        assert_eq!(v["error"]["param"], field);
        assert_eq!(
            v["error"]["code"],
            if field == "extra" {
                "unsupported_field"
            } else {
                "invalid_request"
            }
        );
    }
    for bytes in [
        vec![],
        vec![255],
        vec![b'['; 10000],
        vec![b' '; 16384],
        vec![b' '; 16385],
    ] {
        let large = bytes.len() > 16384;
        let (code, v) = s.call(&s.admin, "PUT", path, bytes, &[]).await;
        assert_eq!(code, if large { 413 } else { 400 });
        assert_eq!(
            v["error"]["code"],
            if large {
                "body_too_large"
            } else {
                "invalid_request"
            }
        );
        assert!(v["error"]["param"].is_null());
    }
    assert_eq!(
        s.call(
            &s.admin,
            "PATCH",
            "/api/requests/ghost",
            r#"{"service_class":"normal"}"#,
            &[]
        )
        .await
        .0,
        404
    );
}

#[tokio::test]
async fn unsafe_changes_preserve_paused_work_and_stale_edits_report_generation() {
    let s = Service::start().await;
    let running = s.submit("running").await;
    let before = s.wait_for(|v| v["groups"][0]["id"].is_number()).await;
    let group = &before["groups"][0];
    let path = format!("/api/groups/{}", group["id"]);
    let version = format!("\"{}\"", group["version"]);
    let (code, pause) = s
        .call(&s.admin, "POST", &format!("{path}/pause"), "", &[&version])
        .await;
    assert_eq!(code, 200, "{pause}");
    assert_eq!(pause["paused"], true);
    let (code, v) = s
        .call(&s.admin, "POST", &format!("{path}/resume"), "", &[&version])
        .await;
    assert_eq!(code, 409);
    assert_eq!(v["error"]["code"], "stale_version");
    let paused = s.status().await;
    assert_eq!(paused["groups"][0]["paused"], true);
    for mode in ["preview", "apply"] {
        let (code, v) = s.settings(mode, 1, 1600).await;
        assert_eq!(code, 409, "{v}");
        assert_eq!(v["error"]["code"], "unsafe_budget", "{v}");
        assert_eq!(v["details"]["blockers"], group["request_ids"]);
        assert!(v["details"]["projected_mib"]["unified"].as_u64().unwrap() > 1600);
    }
    let unchanged = s.status().await;
    assert_eq!(unchanged["generation"], 1);
    assert_eq!(unchanged["groups"], paused["groups"]);
    assert_eq!(unchanged["pools"][0]["budget"], 8000 * MIB);
    for (mode, apply) in [("preview", false), ("apply", true)] {
        let (code, v) = s.settings(mode, 1, 4096).await;
        assert_eq!(code, 200, "{v}");
        assert_eq!(v["applied"], apply);
        assert_eq!(s.status().await["generation"], if apply { 2 } else { 1 });
    }
    let (code, v) = s.settings("apply", 1, 5000).await;
    assert_eq!(code, 409);
    assert_eq!(v["error"]["code"], "stale_version");
    assert_eq!(v["details"]["generation"], 2);
    for (size, message) in [(1023, "at least 1,024 MiB"), (18433, "at most 18,432 MiB")] {
        let (code, v) = s.settings("apply", 2, size).await;
        assert_eq!(code, 400);
        assert!(
            v["error"]["message"].as_str().unwrap().contains(message),
            "{v}"
        );
    }
    let waiting = s.submit("waiting").await;
    let report = s.wait_for(|v| v["queue"]["waiting"] == 1).await;
    let id = report["queue"]["requests"][0]["id"].as_str().unwrap();
    let (code, v) = s
        .call(
            &s.admin,
            "PATCH",
            &format!("/api/requests/{id}"),
            r#"{"service_class":"interactive"}"#,
            &[],
        )
        .await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(
        s.status().await["queue"]["requests"][0]["service_class"],
        "interactive"
    );
    let current = paused["groups"][0]["version"].to_string();
    let (code, v) = s
        .call(&s.admin, "POST", &format!("{path}/resume"), "", &[&current])
        .await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["paused"], false);
    waiting.abort();
    running.abort();
}
