//! Exercise the service dispatcher with two independently supervised workers.
use memory_aware::{
    chat::{Allocation, Dispatcher},
    memory::MIB,
    protocol::{Message, Model},
};
use serde_json::json;
use std::time::Duration;

#[tokio::test]
async fn apply_is_versioned_and_rejection_preserves_the_last_shares() {
    let plan = Allocation {
        minimum: vec![1664 * MIB; 2],
        weights: vec![3, 1],
        total: 8000 * MIB,
        simulated: true,
        gpu_host: None,
        generation: 1,
    };
    let loads = plan
        .shares(plan.total)
        .unwrap()
        .into_iter()
        .enumerate()
        .map(|(i, n)| Message::Load {
            model: Model {
                alias: format!("fake-{i}"),
                backend: "fake".into(),
                path: "fake".into(),
                revision: "0".into(),
            },
            budgets: Some([("unified".into(), n)].into()),
            limits: json!({}),
            victim_order: i as u8,
        })
        .collect();
    let service = Dispatcher::fleet(env!("CARGO_BIN_EXE_memory-aware").into(), loads, plan);
    tokio::time::timeout(Duration::from_secs(30), async {
        while service
            .models()
            .iter()
            .any(|a| service.select(a).unwrap().state() != "ready")
        {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();
    assert!(service.select("unknown").is_none());
    assert_eq!(
        service.budget_action(1, 6000 * MIB, false).await.unwrap()["applied"],
        false
    );
    assert_eq!(
        service.status().await.unwrap()["pools"][0]["budget"],
        8000 * MIB
    );
    assert_eq!(
        service.budget_action(1, 6000 * MIB, true).await.unwrap()["generation"],
        2
    );
    assert_eq!(
        service
            .budget_action(1, 7000 * MIB, true)
            .await
            .unwrap_err(),
        "stale_version"
    );
    assert!(service.budget_action(2, 1500 * MIB, true).await.is_err());
    let report = service.status().await.unwrap();
    let workers = report["workers"].as_array().unwrap();
    let shares: Vec<_> = workers
        .iter()
        .map(|w| w["share"]["unified"].as_u64().unwrap())
        .collect();
    assert!(shares[0] > shares[1]);
    assert_eq!(shares.iter().sum::<u64>(), 6000 * MIB);
    for (w, n) in workers.iter().zip(shares) {
        assert_eq!(w["pools"][0]["budget"], n)
    }
    service.stop(0.);
}
