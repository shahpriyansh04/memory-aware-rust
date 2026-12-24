#![cfg(unix)]
use axum::{Router, body::Body, http::Request, middleware, routing::get};
use memory_aware::{policy::Class, security::*};
use serde_json::json;
use std::{
    fs,
    os::unix::fs::{PermissionsExt, symlink},
    path::PathBuf,
};
use tower::ServiceExt;
fn dir() -> PathBuf {
    std::env::temp_dir().join(format!("security-test-{:016x}", rand::random::<u64>()))
}
#[test]
fn credentials_and_reuse() {
    let path = dir();
    let keys = KeyStore::new(&path);
    let client = keys.create("editor", Class::Normal).unwrap();
    let admin = keys.admin(false).unwrap();
    assert!(keys.admin(false).is_err());
    let content = fs::read_to_string(path.join("keys.json")).unwrap();
    assert!(!content.contains(&client) && !content.contains(&admin));
    assert!(keys.authenticate(&admin).unwrap().unwrap().operator);
    let id = keys.authenticate(&client).unwrap().unwrap().client_id;
    assert!(keys.is_active(&id));
    let other = KeyStore::new(&path);
    other.revoke("editor").unwrap();
    let fresh = other.create("editor", Class::Background).unwrap();
    assert!(!keys.is_active(&id));
    assert_eq!(
        keys.authenticate(&fresh).unwrap().unwrap().client_id,
        "editor#2"
    );
    other.admin(true).unwrap();
    assert!(keys.authenticate(&admin).unwrap().is_none());
    fs::remove_dir_all(path).unwrap();
}
#[test]
fn file_permissions_and_symlinks() {
    let path = dir();
    let keys = KeyStore::new(&path);
    let token = keys.admin(false).unwrap();
    let f = path.join("keys.json");
    fs::set_permissions(&f, fs::Permissions::from_mode(0o644)).unwrap();
    assert!(keys.authenticate(&token).is_err());
    assert!(keys.admin(true).is_err());
    fs::rename(&f, path.join("other")).unwrap();
    symlink(path.join("other"), &f).unwrap();
    assert!(keys.authenticate(&token).is_err());
    fs::remove_dir_all(path).unwrap();
}
#[test]
fn settings_atomic_save_rejects_secrets_and_unknown_keys() {
    let path = dir();
    let f = path.join("settings.toml");
    save_settings(&f, json!({"model":"tiny","limits.max_active":5})).unwrap();
    let data = fs::read_to_string(&f).unwrap();
    for change in [
        json!({"port":0}),
        json!({"bad":5}),
        json!({"model":"mek_12345678901234567890"}),
        json!({"limits":{"typo":3}}),
    ] {
        assert!(save_settings(&f, change).is_err());
        assert_eq!(fs::read_to_string(&f).unwrap(), data);
    }
    let out = load_settings(&f, json!({"port":10001})).unwrap();
    assert_eq!(out.port, 10001);
    assert_eq!(out.limits["max_active"], 5);
    fs::remove_dir_all(path).unwrap();
}
#[tokio::test]
async fn local_boundary() {
    let path = dir();
    let keys = KeyStore::new(&path);
    let token = keys.create("editor", Class::Normal).unwrap();
    let admin = keys.admin(false).unwrap();
    let app = Router::new()
        .route("/api/status", get(|| async { "ok" }))
        .layer(middleware::from_fn_with_state((keys, 9000u16), guard));
    for (host, origin, key, status) in [
        ("other:9000", "http://localhost:9000", &admin, 400),
        ("localhost:9000", "http://other:9000", &admin, 400),
        ("localhost:9000", "http://localhost:9000", &token, 403),
        ("127.0.0.1:9000", "http://localhost:9000", &admin, 200),
    ] {
        let req = Request::builder()
            .uri("/api/status")
            .header("host", host)
            .header("origin", origin)
            .header("authorization", format!("Bearer {key}"))
            .body(Body::empty())
            .unwrap();
        assert_eq!(app.clone().oneshot(req).await.unwrap().status(), status);
    }
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn concurrent_writers_do_not_drop_keys() {
    let path = dir();
    let keys = KeyStore::new(&path);
    let threads: Vec<_> = (0..8)
        .map(|n| {
            let keys = keys.clone();
            std::thread::spawn(move || {
                keys.create(&format!("client{n}"), Class::Interactive)
                    .unwrap()
            })
        })
        .collect();
    for (n, thread) in threads.into_iter().enumerate() {
        let key = thread.join().unwrap();
        let principal = keys.authenticate(&key).unwrap().unwrap();
        assert_eq!(principal.client_id, format!("client{n}"));
    }
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn service_and_calibration_enforce_budget_before_starting() {
    let path = dir();
    fs::create_dir_all(&path).unwrap();
    for action in ["serve", "calibrate"] {
        for (amount, expected) in [("1023", "1,024 to "), ("1024", "needs about")] {
            let result = std::process::Command::new(env!("CARGO_BIN_EXE_memory-aware"))
                .env("HOME", &path)
                .env("XDG_DATA_HOME", &path)
                .args([action, "fake", "--budget", amount])
                .output()
                .unwrap();
            assert_eq!(result.status.code(), Some(2));
            assert!(String::from_utf8_lossy(&result.stderr).contains(expected));
        }
    }
    fs::remove_dir_all(path).unwrap();
}
