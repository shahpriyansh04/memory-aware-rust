#[test]
fn discover() {
    assert!(memory_aware::COMMANDS.contains(&"version"));
    assert!(memory_aware::ROUTES.contains(&"/healthz"));
}
#[test]
fn health_is_independent_of_readiness() {
    use memory_aware::gateway::probe;
    assert_eq!(probe("/healthz", false), 200);
    assert_eq!(probe("/readyz", false), 503);
    assert_eq!(probe("/readyz", true), 200);
    assert_eq!(probe("/unknown", true), 404);
}
#[test]
fn policy_is_independent_of_io() {
    for source in [
        include_str!("../src/policy.rs"),
        include_str!("../src/memory.rs"),
    ] {
        for dependency in [
            "crate::engine",
            "crate::worker",
            "crate::mlx",
            "crate::gateway",
            "std::process",
            "std::net",
            "std::fs",
            "std::time",
        ] {
            assert!(
                !source.contains(dependency),
                "unexpected dependency {dependency}"
            );
        }
    }
}
