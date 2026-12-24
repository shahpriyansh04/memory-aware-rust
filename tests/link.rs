use memory_aware::{
    protocol::{Chat, Message, Model},
    supervisor::Supervisor,
};
use serde_json::json;

fn worker() -> Supervisor {
    Supervisor::start(
        env!("CARGO_BIN_EXE_memory-aware"),
        Message::Load {
            model: Model {
                alias: "test".into(),
                backend: "fake".into(),
                path: String::new(),
                revision: "fake".into(),
            },
            budgets: None,
            victim_order: 0,
            limits: json!({"tokenization_jobs":1,"waiting_bodies":2}),
        },
    )
    .unwrap()
}
fn submit(id: &str) -> Message {
    Message::Submit {
        request_id: id.into(),
        client_id: id.into(),
        service_class: "normal".into(),
        messages: vec![Chat {
            role: "user".into(),
            content: "Test".into(),
        }],
        max_output_tokens: 8.try_into().unwrap(),
        sampling: json!({}),
        stop: vec![],
    }
}
#[test]
fn ack_releases_one_slot_and_cancel_skips_unsent() {
    let mut s = worker();
    for id in ["first", "second", "third"] {
        s.send(submit(id)).unwrap()
    }
    assert_eq!(s.intake(), (1, 2));
    assert_eq!(
        s.send(submit("fourth")).unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    s.cancel_clients(&["second".to_owned()].into()).unwrap();
    assert_eq!(s.intake(), (1, 1));
    assert!(
        matches!(s.next_event().unwrap(),Message::Failed{request_id,reason,..} if request_id=="second"&&reason.as_deref()==Some("canceled_operator"))
    );
    let mut acks = vec![];
    let mut finished = 0;
    for _ in 0..80 {
        match s.next_event().unwrap() {
            Message::Reply { call_id, .. } => {
                acks.push(call_id);
                assert_eq!(s.intake(), (usize::from(acks.len() == 1), 0));
            }
            Message::Failed { .. } => panic!("unexpected failure"),
            Message::Finished { .. } => {
                finished += 1;
                if finished == 2 {
                    break;
                }
            }
            _ => (),
        }
    }
    assert_eq!(acks, ["first", "third"]);
    assert_eq!(finished, 2);
}
#[test]
fn drain_cancels_unsent_before_ack() {
    let mut s = worker();
    s.send(submit("first")).unwrap();
    s.send(submit("waiting")).unwrap();
    s.send(Message::Drain { grace_s: 0.0 }).unwrap();
    assert!(
        matches!(s.next_event().unwrap(),Message::Failed{request_id,reason,..} if request_id=="waiting"&&reason.as_deref()==Some("canceled_shutdown"))
    );
    s.stop(0.).unwrap();
    assert_eq!(s.intake(), (0, 0));
}
