use memory_aware::protocol::{Chat, Message::*, Model, receive, send};
use std::{
    io::Write,
    process::{Command, Stdio},
};

fn spawn() -> std::process::Child {
    Command::new(env!("CARGO_BIN_EXE_memory-aware"))
        .arg("worker")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap()
}
#[test]
fn early_submit_status_and_drain() {
    let mut p = spawn();
    let mut pipe = p.stdin.take().unwrap();
    let w = &mut pipe;
    let r = p.stdout.as_mut().unwrap();
    send(&mut *w, Hello).unwrap();
    assert!(matches!(receive(&mut *r), Ok(Hello)));
    assert!(matches!(receive(&mut *r),Ok(State{state,..}) if state=="starting"));
    send(
        &mut *w,
        Submit {
            request_id: "a".into(),
            client_id: "c".into(),
            service_class: "normal".into(),
            messages: vec![Chat {
                role: "user".into(),
                content: "hi".into(),
            }],
            max_output_tokens: 1.try_into().unwrap(),
            sampling: Default::default(),
            stop: vec![],
        },
    )
    .unwrap();
    assert!(matches!(receive(&mut *r),Ok(Failed{code,..}) if code=="loading"));
    send(
        &mut *w,
        GetStatus {
            call_id: "s".into(),
        },
    )
    .unwrap();
    assert!(matches!(receive(&mut *r),Ok(Status{report,..}) if report["generation"]==1));
    send(w, Drain { grace_s: 0. }).unwrap();
    assert!(p.wait().unwrap().success());
}
#[test]
fn wrong_version_answers_then_exits() {
    let mut p = spawn();
    let mut pipe = p.stdin.take().unwrap();
    let w = &mut pipe;
    let r = p.stdout.as_mut().unwrap();
    let data = br#"{"protocol_version":2,"type":"hello"}"#;
    w.write_all(&(data.len() as u32).to_be_bytes()).unwrap();
    w.write_all(data).unwrap();
    assert!(matches!(receive(r), Ok(Hello)));
    assert_eq!(p.wait().unwrap().code(), Some(2));
}
#[test]
fn refused_load_hides_path() {
    let mut p = spawn();
    let mut pipe = p.stdin.take().unwrap();
    let w = &mut pipe;
    let r = p.stdout.as_mut().unwrap();
    send(
        w,
        Load {
            model: Model {
                alias: "x".into(),
                path: "private-path".into(),
                revision: "test".into(),
                backend: "mlx".into(),
            },
            limits: Default::default(),
            budgets: None,
            victim_order: 0,
        },
    )
    .unwrap();
    assert!(matches!(receive(&mut *r),Ok(State{state,..}) if state=="loading"));
    assert!(
        matches!(receive(r),Ok(State{state,reason}) if state=="failed"&&!reason.contains("private-path"))
    );
    assert_eq!(p.wait().unwrap().code(), Some(3));
}
