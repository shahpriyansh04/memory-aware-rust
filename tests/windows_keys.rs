#![cfg(windows)]
use memory_aware::{policy::Class, security::KeyStore};
#[test]
fn windows_keys_are_protected_and_rotatable() {
    let root = std::env::temp_dir().join(format!("windows-keys-{:016x}", rand::random::<u64>()));
    let store = KeyStore::new(&root);
    let key = store.create("alice", Class::Interactive).unwrap();
    assert!(store.authenticate(&key).unwrap().is_some());
    store.revoke("alice").unwrap();
    assert!(store.authenticate(&key).unwrap().is_none());
    let admin = store.admin(false).unwrap();
    assert_ne!(store.admin(true).unwrap(), admin);
    let file = root.join("keys.json");
    let copy = root.join("public");
    std::fs::write(&copy, std::fs::read(&file).unwrap()).unwrap();
    std::fs::rename(copy, file).unwrap();
    assert!(KeyStore::new(&root).authenticate(&key).is_err());
    std::fs::remove_dir_all(root).unwrap();
}
