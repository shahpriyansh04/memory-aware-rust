use memory_aware::chat::validate;
use serde_json::json;
#[test]
fn validation_understands_client_defaults_and_text_parts() {
    let mut body = json!({"model":"test","messages":[{"role":"system","content":"you"},{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"β"}]}],"tools":[],"n":1.0,"frequency_penalty":0,"logprobs":false,"max_completion_tokens":32,"stream":true,"stream_options":{"include_usage":true},"stop":"end"});
    let (m, n, params, stop, stream, usage) = validate(&body).unwrap();
    assert_eq!(m[1].content, "aβ");
    assert_eq!(n, 32);
    assert!(stream && usage);
    assert_eq!(stop, ["end"]);
    assert_eq!(params["temperature"], 0.);
    body["max_tokens"] = json!(1);
    assert!(validate(&body).is_err());
}
#[test]
fn unsupported_fields_and_invalid_options_fail_closed() {
    for (k, v, code) in [
        ("stream", json!(1), "invalid_request"),
        ("temperature", json!(2.01), "invalid_request"),
        ("top_p", json!(0), "invalid_request"),
        ("sorry", json!("private"), "unsupported_field"),
        ("tools", json!([1]), "unsupported_field"),
        ("stop", json!([""]), "invalid_request"),
        ("max_tokens", json!(false), "invalid_request"),
        ("max_tokens", json!(4097), "invalid_request"),
        (
            "messages",
            json!([{"role":"assistant","content":"a"}]),
            "invalid_request",
        ),
    ] {
        let mut b = json!({"model":"test","messages":[{"role":"user","content":"a"}]});
        b[k] = v;
        assert_eq!(validate(&b).err(), Some(code));
    }
}

#[tokio::test]
async fn routed_completion_and_stream() {
    use axum::{
        Extension,
        body::{Body, to_bytes},
        http::Request,
    };
    use memory_aware::{
        app::App,
        chat::{Dispatcher, routes},
        policy::Class,
        protocol::{Message, Model},
        security::Principal,
        supervisor::Supervisor,
    };
    use tower::ServiceExt;
    let s = Supervisor::start(
        env!("CARGO_BIN_EXE_memory-aware"),
        Message::Load {
            model: Model {
                alias: "test".into(),
                backend: "fake".into(),
                path: "".into(),
                revision: "test".into(),
            },
            budgets: None,
            limits: json!({}),
            victim_order: 0,
        },
    )
    .unwrap();
    let worker = Dispatcher::new(s);
    let app = routes()
        .layer(Extension(Principal {
            client_id: "test".into(),
            class: Class::Normal,
            operator: false,
        }))
        .with_state(App {
            worker: worker.clone(),
        });
    for stream in [true, false] {
        let b = json!({"model":"test","messages":[{"role":"user","content":"a"}],"stream":stream,"stream_options":{"include_usage":true},"max_tokens":4});
        let req = Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .header("x-queue-events", "1")
            .body(Body::from(b.to_string()))
            .unwrap();
        let r = app.clone().oneshot(req).await.unwrap();
        assert_eq!(r.status(), 200);
        assert!(r.headers().contains_key("x-request-id"));
        let body =
            String::from_utf8(to_bytes(r.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();
        assert!(body.contains("completion_tokens"));
        if stream {
            assert!(body.ends_with("data: [DONE]\n\n"));
            assert!(body.contains("chat.completion.chunk"))
        } else {
            let v: serde_json::Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["usage"]["completion_tokens"], 4);
        }
    }
    for (k, v, field) in [
        ("seed", json!(1), "seed"),
        ("best_of", json!(2), "best_of"),
        ("temperature", json!(9), "temperature"),
        ("max_tokens", json!(0), "max_tokens"),
        (
            "messages",
            json!([{"role":"robot","content":"private"}]),
            "messages[0].role",
        ),
    ] {
        let mut b = json!({"model":"test","messages":[{"role":"user","content":"private"}]});
        b[k] = v;
        let req = Request::post("/v1/chat/completions")
            .body(Body::from(b.to_string()))
            .unwrap();
        let r = app.clone().oneshot(req).await.unwrap();
        assert_eq!(r.status(), 400);
        let body = to_bytes(r.into_body(), 4096).await.unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(parsed["error"]["param"], field);
        assert!(!parsed.to_string().contains("private"));
    }
    worker.stop(0.);
}
