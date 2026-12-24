use memory_aware::{
    protocol::{Chat, Message, Model},
    supervisor::Supervisor,
};

fn job(id: &str, reply: u64) -> Message {
    Message::Submit {
        request_id: id.into(),
        client_id: "test".into(),
        service_class: "normal".into(),
        messages: vec![Chat {
            role: "user".into(),
            content: "Hello".into(),
        }],
        max_output_tokens: reply.try_into().unwrap(),
        sampling: serde_json::json!({}),
        stop: vec![],
    }
}

#[test]
fn interrupted_stream_is_failed_and_worker_restarts() {
    let load = Message::Load {
        model: Model {
            alias: "fake".into(),
            backend: "fake".into(),
            path: "fake".into(),
            revision: "fake".into(),
        },
        budgets: None,
        victim_order: 0,
        limits: serde_json::json!({}),
    };
    let mut s = Supervisor::start(env!("CARGO_BIN_EXE_memory-aware"), load).unwrap();
    s.send(job("before", 4096)).unwrap();
    assert_eq!(
        s.send(job("before", 1)).unwrap_err().kind(),
        std::io::ErrorKind::AlreadyExists
    );
    let mut interrupted = false;
    let mut failed = 0;
    let mut recovered = false;
    for _ in 0..5000 {
        match s.next_event().unwrap() {
            Message::Delta { .. } if !interrupted => {
                s.kill().unwrap();
                interrupted = true;
            }
            Message::Failed {
                request_id, reason, ..
            } => {
                assert_eq!(request_id, "before");
                assert_eq!(reason.as_deref(), Some("failed_worker"));
                failed += 1;
            }
            Message::Ready { .. } => {
                recovered = true;
                break;
            }
            Message::Finished { .. } => panic!("unexpected completion"),
            _ => (),
        }
    }
    assert!(interrupted && recovered && s.ready());
    assert_eq!(s.models(), ["fake"]);
    assert_eq!(s.restarts(), 1);
    assert_eq!(failed, 1);
    s.send(job("after", 1)).unwrap();
    let mut done = false;
    for _ in 0..20 {
        if let Message::Finished { request_id, .. } = s.next_event().unwrap() {
            assert_eq!(request_id, "after");
            done = true;
            break;
        }
    }
    assert!(done);
    s.send(Message::Drain { grace_s: 0.0 }).unwrap();
    assert!(!s.ready());
    for _ in 0..10 {
        if matches!(s.next_event(),Ok(Message::State{state,..}) if state=="stopped") {
            return;
        }
    }
    panic!("did not stop")
}

fn start(backend: &str, path: &str) -> Supervisor {
    Supervisor::start(
        env!("CARGO_BIN_EXE_memory-aware"),
        Message::Load {
            model: Model {
                alias: "test".into(),
                backend: backend.into(),
                path: path.into(),
                revision: "test".into(),
            },
            budgets: None,
            victim_order: 0,
            limits: serde_json::json!({}),
        },
    )
    .unwrap()
}
#[test]
fn stop_and_budget() {
    let mut s = start("fake", "");
    let mut req = job("stop", 20);
    if let Message::Submit { stop, .. } = &mut req {
        stop.push("xx".into())
    }
    s.send(req).unwrap();
    loop {
        match s.next_event().unwrap() {
            Message::Delta { .. } | Message::Failed { .. } => panic!("stop leaked or failed"),
            Message::Finished {
                finish_reason,
                usage,
                ..
            } => {
                assert_eq!(finish_reason, "stop");
                assert_eq!(usage["completion_tokens"], 2);
                break;
            }
            _ => (),
        }
    }
    for (budget, g, expected) in [
        (1, 0, Some("invalid_state")),
        (8u64 << 30, 0, Some("invalid_state")),
        (8u64 << 30, 0, Some("invalid_state")),
    ] {
        s.send(Message::ApplyBudget {
            call_id: "budget".into(),
            generation: g,
            budgets: [("unified".into(), budget)].into(),
        })
        .unwrap();
        loop {
            if let Message::Reply { error, .. } = s.next_event().unwrap() {
                assert_eq!(error.as_deref(), expected);
                break;
            }
        }
    }
}
#[test]
#[ignore = "local model required"]
fn mlx_subprocess() {
    let model = Model {
        alias: "test".into(),
        backend: "mlx".into(),
        path: std::env::var("MLX_MODEL").unwrap(),
        revision: "test".into(),
    };
    memory_aware::calibration::measure(&model, 2048, 2, 256).unwrap();
    let mut s = start("mlx", &model.path);
    s.send(job("real", 8)).unwrap();
    for _ in 0..40 {
        match s.next_event().unwrap() {
            Message::Finished { usage, .. } => {
                assert!(usage["completion_tokens"].as_u64().unwrap() > 0);
                return;
            }
            Message::Failed { message, .. } => panic!("{message}"),
            _ => (),
        }
    }
    panic!("missing terminal event")
}
#[test]
fn status_and_cancel() {
    let mut s = start("fake", "");
    s.send(job("active", 4096)).unwrap();
    loop {
        match s.next_event().unwrap() {
            Message::Admitted { .. } => break,
            Message::Failed { .. } | Message::Finished { .. } => panic!("request not admitted"),
            _ => (),
        }
    }
    s.send(Message::GetStatus {
        call_id: "status".into(),
    })
    .unwrap();
    loop {
        if let Message::Status { report, .. } = s.next_event().unwrap() {
            assert_eq!(report["requests"][0]["id"], "active");
            assert_eq!(report["groups"][0]["request_ids"][0], "active");
            assert!(report["pools"][0]["reserved"].as_u64().unwrap() > 0);
            break;
        }
    }
    s.send(Message::Cancel {
        request_id: "active".into(),
        reason: None,
    })
    .unwrap();
    loop {
        match s.next_event().unwrap() {
            Message::Failed { reason, .. } => {
                assert_eq!(reason.as_deref(), Some("canceled_client"));
                break;
            }
            Message::Finished { .. } => panic!("cancel ignored"),
            _ => (),
        }
    }
}

#[test]
fn gateway_binds_once_and_drains() {
    use memory_aware::gateway::Service;
    use std::io::{Read, Write};
    let load = Message::Load {
        model: Model {
            alias: "test".into(),
            backend: "fake".into(),
            path: "fake".into(),
            revision: "fake".into(),
        },
        budgets: None,
        limits: serde_json::json!({}),
        victim_order: 0,
    };
    let binary = env!("CARGO_BIN_EXE_memory-aware");
    let mut service = Service::start(binary, load.clone(), 0).unwrap();
    let port = service.port();
    assert!(Service::start(binary, load, port).is_err());
    for (path, status) in [("/readyz", "200"), ("/healthz", "200"), ("/unknown", "404")] {
        let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        write!(stream, "GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        assert!(response.starts_with(&format!("HTTP/1.1 {status}")));
    }
    service.stop(0.0).unwrap();
    service.stop(0.0).unwrap();
    assert!(service.gateway.worker.pid().is_none());
}
