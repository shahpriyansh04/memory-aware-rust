#[test]
fn discover() {
    assert!(memory_aware::COMMANDS.contains(&"version"));
    assert!(memory_aware::ROUTES.contains(&"/health"));
}
