use memory_aware::{
    operator::{Registry, reasons},
    protocol::Message,
};
#[test]
fn isolation_and_retention() {
    let r = Registry::default();
    assert!(r.begin("private", "same", "a", "test", "normal"));
    assert!(!r.begin("duplicate", "same", "a", "test", "normal"));
    assert!(r.begin("other", "same", "b", "test", "normal"));
    assert_eq!(r.list("b", false)[0]["id"], "same");
    assert_eq!(r.list("", true)[0]["id"], "other");
    for i in 0..201 {
        let id = format!("req{i}");
        assert!(r.begin(&id, &id, "b", "test", "normal"));
        r.event(&Message::Failed {
            request_id: id,
            code: "busy".into(),
            message: "secret".into(),
            param: None,
            reason: Some("expired".into()),
        });
    }
    assert_eq!(r.list("b", false).len(), 201);
    assert_eq!(r.list("a", false).len(), 1);
    assert!(r.list("c", false).is_empty());
    assert_eq!(reasons().as_object().unwrap().len(), 21);
}

#[tokio::test]
async fn owner_and_operator_routes() {
    use axum::{
        Extension,
        body::{Body, to_bytes},
        http::Request,
    };
    use memory_aware::{
        app::App, chat::Dispatcher, operator::router, policy::Class, protocol::Model,
        security::Principal, supervisor::Supervisor,
    };
    use tower::ServiceExt;
    let supervisor = Supervisor::start(
        env!("CARGO_BIN_EXE_memory-aware"),
        Message::Load {
            model: Model {
                alias: "test".into(),
                backend: "fake".into(),
                path: "".into(),
                revision: "1".into(),
            },
            budgets: None,
            limits: serde_json::json!({}),
            victim_order: 0,
        },
    )
    .unwrap();
    let worker = Dispatcher::new(supervisor);
    worker
        .registry
        .begin("internal", "public", "owner", "test", "normal");
    for (who, method, path, status) in [
        ("other", "GET", "/api/requests/public", 404),
        ("other", "DELETE", "/api/requests/public", 404),
        ("owner", "GET", "/api/requests/internal", 404),
        ("owner", "GET", "/api/requests/public", 200),
        ("owner", "GET", "/api/status", 403),
        ("operator", "GET", "/api/status", 200),
        ("operator", "GET", "/api/requests/internal", 200),
        ("owner", "DELETE", "/api/requests/public", 202),
        ("owner", "GET", "/", 200),
    ] {
        let app = router()
            .layer(Extension(Principal {
                client_id: who.into(),
                operator: who == "operator",
                class: Class::Normal,
            }))
            .with_state(App {
                worker: worker.clone(),
            });
        let req = Request::builder()
            .method(method)
            .uri(path)
            .body(Body::empty())
            .unwrap();
        let r = app.oneshot(req).await.unwrap();
        assert_eq!(r.status(), status, "{who} {path}");
        if path == "/" {
            assert!(r.headers().contains_key("content-security-policy"))
        }
        if status == 200 && path == "/api/status" {
            let data: serde_json::Value =
                serde_json::from_slice(&to_bytes(r.into_body(), 1 << 20).await.unwrap()).unwrap();
            assert!(data["reasons"]["wait_memory"].is_string());
        }
    }
    worker.stop(0.);
}
