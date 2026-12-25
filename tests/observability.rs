use memory_aware::{operator::Registry, protocol::Message};
use serde_json::json;

#[test]
fn outcomes_survive_history_eviction_and_exclude_private_values() {
    let r = Registry::default();
    for n in 0..250 {
        let id = format!("secret-{n}");
        assert!(r.begin(&id, &id, "private-client", "private-alias", "normal"));
        r.event(&Message::Admitted {
            request_id: id.clone(),
            prompt_tokens: 6,
            reason: "admitted_join".into(),
        });
        r.event(&Message::Delta {
            request_id: id.clone(),
            completion_tokens: 1,
            text: "secret-reply".into(),
        });
        let end = Message::Finished {
            request_id: id,
            finish_reason: "stop".into(),
            usage: json!({"completion_tokens":2}),
        };
        r.event(&end);
        r.event(&end);
    }
    assert_eq!(r.list("private-client", false).len(), 200);
    let (metrics,diagnostics)=r.metrics().export(&json!({"state":"ready","pools":[{"kind":"private-name","id":"secret-pool","available":123}],"requests":[{"state":"secret-state","service_class":"secret-class","reason":"private-reason","id":"secret-id"}]}),&["fake".into()]);
    for fragment in ["secret", "private"] {
        assert!(!metrics.contains(fragment));
        assert!(!diagnostics.to_string().contains(fragment));
    }
    assert!(metrics.contains("engine_completion_tokens_total{class=\"normal\"} 500\n"));
    assert!(metrics.contains("engine_first_text_seconds_count{class=\"normal\"} 250\n"));
    assert_eq!(diagnostics["decisions"]["ended"][0]["count"], 250);
    assert_eq!(diagnostics["decisions"]["ended"][0]["reason"], "none");
}
#[test]
fn unknown_labels_cannot_create_unbounded_series() {
    let r = Registry::default();
    for n in 0..1000 {
        let id = format!("untrusted-{n}");
        assert!(r.begin(&id, &id, &id, &id, &id));
        r.event(&Message::Failed {
            request_id: id.clone(),
            reason: Some(id.clone()),
            message: id.clone(),
            code: id,
            param: None,
        });
    }
    let (text, doc) = r.metrics().export(&json!({}), &[]);
    assert!(!text.contains("untrusted"));
    assert_eq!(
        text.lines()
            .filter(|l| l.starts_with("engine_requests_ended_total"))
            .count(),
        1
    );
    assert_eq!(doc["decisions"]["ended"][0]["count"], 1000);
}
