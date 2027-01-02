//! Local gateway trust boundary and verifier-only credential storage.
use crate::policy::Class;
use axum::{
    Json,
    extract::{Request, State},
    http::StatusCode,
    middleware::Next,
    response::{IntoResponse, Response},
};
use rand::{RngCore, rngs::OsRng};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
};
use subtle::ConstantTimeEq;

const PRIVATE: &str = "Cannot access a private engine file. Check its owner and permissions.";
const INVALID: &str = "Invalid engine settings. Check names, ranges and types.";
fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

#[cfg(unix)]
fn private(path: &Path, mode: &str) -> io::Result<File> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let f = fs::OpenOptions::new()
        .read(true)
        .write(mode != "read")
        .create(mode == "lock")
        .create_new(mode == "new")
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let m = f.metadata()?;
    // SAFETY: geteuid has no arguments or preconditions.
    if !m.is_file()
        || m.mode() & 0o077 != 0
        || m.nlink() != 1
        || m.uid() != unsafe { libc::geteuid() }
    {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    Ok(f)
}
#[cfg(windows)]
use crate::platform::windows::private;
#[cfg(not(any(unix, windows)))]
fn private(_: &Path, _: &str) -> io::Result<File> {
    Err(io::ErrorKind::Unsupported.into())
}
fn private_parent(path: &Path) -> Result<&Path, String> {
    let dir = parent(path);
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.recursive(true).create(dir).map_err(|_| PRIVATE)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = dir.symlink_metadata().map_err(|_| PRIVATE)?;
        // SAFETY: geteuid reads the process effective user ID.
        if !meta.is_dir() || meta.mode() & 0o022 != 0 || meta.uid() != unsafe { libc::geteuid() } {
            return Err(PRIVATE.into());
        }
    }
    Ok(dir)
}
fn locked(path: &Path) -> Result<File, String> {
    let dir = private_parent(path)?;
    let file = private(&dir.join(".engine.lock"), "lock").map_err(|_| PRIVATE)?;
    file.lock().map_err(|_| PRIVATE)?;
    Ok(file)
}
fn atomic(path: &Path, data: &[u8]) -> Result<(), String> {
    let dir = parent(path);
    let tmp = dir.join(format!(".save-{:016x}", OsRng.next_u64()));
    let mut file = private(&tmp, "new").map_err(|_| PRIVATE)?;
    let result = file
        .write_all(data)
        .and_then(|_| file.sync_all())
        .and_then(|_| fs::rename(&tmp, path));
    #[cfg(unix)]
    let result = result.and_then(|_| File::open(dir)?.sync_all());
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result.map_err(|_| PRIVATE.to_string())
}
/// Replace a file that only this user can read. Links are refused, not followed.
pub fn write_private(path: &Path, data: &[u8]) -> Result<(), String> {
    private_parent(path)?;
    if path.symlink_metadata().is_ok_and(|m| m.is_symlink()) {
        return Err(PRIVATE.into());
    }
    atomic(path, data)
}
pub fn is_private(path: &Path) -> bool {
    private(path, "read").is_ok()
}
#[derive(Clone, Debug)]
pub struct Principal {
    pub client_id: String,
    pub class: Class,
    pub operator: bool,
}
#[derive(Serialize, Deserialize)]
struct Entry {
    serial: u64,
    class: Class,
    verifier: Option<String>,
}
impl Entry {
    fn id(&self, name: &str) -> String {
        if self.serial == 1 {
            name.into()
        } else {
            format!("{name}#{}", self.serial)
        }
    }
}
#[derive(Serialize, Deserialize)]
struct Keys {
    version: u32,
    keys: BTreeMap<String, Entry>,
}
#[derive(Clone)]
pub struct KeyStore {
    path: PathBuf,
    known: Arc<RwLock<Vec<String>>>,
}
fn secret(s: &str) -> bool {
    ["mek_", "hf_", "sk-"].iter().any(|prefix| {
        s.match_indices(prefix).any(|(i, _)| {
            s[i + prefix.len()..]
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
                .count()
                >= 20
        })
    })
}
fn valid_name(s: &str) -> bool {
    s.len() <= 64
        && s.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        && !s.starts_with("mek_")
        && !secret(s)
}
fn verifier(key: &str) -> String {
    format!("{:x}", Sha256::digest(key.as_bytes()))
}
impl KeyStore {
    pub fn new(dir: impl AsRef<Path>) -> Self {
        Self {
            path: dir.as_ref().join("keys.json"),
            known: Default::default(),
        }
    }
    fn load(&self) -> Result<Keys, String> {
        let mut data = String::new();
        let keys = match private(&self.path, "read") {
            Ok(mut file) => {
                file.read_to_string(&mut data).map_err(|_| PRIVATE)?;
                let keys: Keys = serde_json::from_str(&data).map_err(|_| PRIVATE)?;
                if keys.version != 1
                    || keys.keys.iter().any(|(name, e)| {
                        !valid_name(name)
                            || e.serial == 0
                            || e.verifier.as_ref().is_some_and(|v| {
                                v.len() != 64 || !v.bytes().all(|b| b.is_ascii_hexdigit())
                            })
                    })
                {
                    return Err(PRIVATE.into());
                }
                keys
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => Keys {
                version: 1,
                keys: Default::default(),
            },
            _ => return Err(PRIVATE.into()),
        };
        *self.known.write().map_err(|_| PRIVATE)? = keys
            .keys
            .iter()
            .filter(|(_, e)| e.verifier.is_some())
            .map(|(name, e)| e.id(name))
            .collect();
        Ok(keys)
    }
    pub fn is_active(&self, id: &str) -> bool {
        let _ = self.load();
        self.known
            .read()
            .is_ok_and(|ids| ids.iter().any(|s| s == id))
    }
    pub fn authenticate(&self, token: &str) -> Result<Option<Principal>, String> {
        let key = verifier(token);
        let mut result = None;
        for (name, e) in self.load()?.keys {
            if let Some(v) = &e.verifier
                && bool::from(v.as_bytes().ct_eq(key.as_bytes()))
            {
                result = Some(Principal {
                    client_id: e.id(&name),
                    class: e.class,
                    operator: name == "operator",
                });
            }
        }
        Ok(result)
    }
    fn issue(&self, name: &str, class: Class, reset: bool) -> Result<String, String> {
        let _lock = locked(&self.path)?;
        let mut keys = self.load()?;
        let mut serial = 1;
        if let Some(old) = keys.keys.get(name) {
            if old.verifier.is_some() && !reset {
                return Err("Key already exists. Revoke the client or use reset-admin.".into());
            }
            serial = old.serial.checked_add(1).ok_or(PRIVATE)?;
        }
        let mut random = [0u8; 32];
        OsRng.try_fill_bytes(&mut random).map_err(|_| PRIVATE)?;
        let key = format!("mek_{:x}", Sha256::digest(random));
        keys.keys.insert(
            name.to_string(),
            Entry {
                serial,
                class,
                verifier: Some(verifier(&key)),
            },
        );
        atomic(&self.path, &serde_json::to_vec(&keys).map_err(|_| PRIVATE)?)?;
        Ok(key)
    }
    pub fn create(&self, name: &str, class: Class) -> Result<String, String> {
        if !valid_name(name) || name == "operator" {
            return Err("Invalid or reserved client name.".into());
        }
        self.issue(name, class, false)
    }
    pub fn admin(&self, reset: bool) -> Result<String, String> {
        self.issue("operator", Class::Interactive, reset)
    }
    pub fn revoke(&self, name: &str) -> Result<(), String> {
        if name == "operator" {
            return Err("Use reset-admin.".into());
        }
        let _lock = locked(&self.path)?;
        let mut keys = self.load()?;
        keys.keys
            .get_mut(name)
            .and_then(|e| e.verifier.take())
            .ok_or("Unknown or revoked client.")?;
        atomic(&self.path, &serde_json::to_vec(&keys).map_err(|_| PRIVATE)?)
    }
}
pub fn key_cli(dir: &Path, args: &[String]) -> Result<(), String> {
    let store = KeyStore::new(dir);
    let token = match args {
        [a] if a == "show-admin" || a == "reset-admin" => store.admin(a == "reset-admin")?,
        [a, name] if a == "revoke" => return store.revoke(name),
        [a, name, flag, class] if a == "create" && flag == "--class" => store.create(
            name,
            serde_json::from_value(json!(class)).map_err(|_| "Unknown service class.")?,
        )?,
        _ => {
            return Err(
                "Usage: key create NAME --class CLASS | revoke NAME | show-admin | reset-admin"
                    .into(),
            );
        }
    };
    println!("{token}");
    Ok(())
}

fn reject(status: StatusCode, code: &str, param: Option<&str>) -> Response {
    let kind = match status.as_u16() {
        401 | 403 => "authentication_error",
        500.. => "server_error",
        _ => "invalid_request_error",
    };
    (
        status,
        Json(json!({"error":{"code":code,"type":kind,"message":"Request refused.","param":param}})),
    )
        .into_response()
}
pub async fn guard(
    State((keys, port)): State<(KeyStore, u16)>,
    mut req: Request,
    next: Next,
) -> Response {
    let local = |s: &str| {
        ["localhost", "127.0.0.1", "[::1]"].iter().any(|name| {
            s.eq_ignore_ascii_case(&format!("{name}:{port}"))
                || (port == 80 && s.eq_ignore_ascii_case(name))
        })
    };
    let headers = req.headers();
    if headers.get_all("host").iter().count() != 1 || !headers["host"].to_str().is_ok_and(local) {
        return reject(StatusCode::BAD_REQUEST, "invalid_request", Some("Host"));
    }
    for v in headers.get_all("origin") {
        if !v.to_str().is_ok_and(|s| {
            s.to_ascii_lowercase()
                .strip_prefix("http://")
                .is_some_and(local)
        }) {
            return reject(StatusCode::BAD_REQUEST, "invalid_request", Some("Origin"));
        }
    }
    let path = req.uri().path();
    if matches!(
        path,
        "/" | "/ui/style.css" | "/ui/app.js" | "/healthz" | "/readyz"
    ) {
        return next.run(req).await;
    }
    // Only an address and a method that exist ask for a key. The router refuses the others.
    let known = path == "/metrics" || path.starts_with("/api/") || path.starts_with("/v1/");
    if req.method() == "HEAD" {
        return reject(StatusCode::METHOD_NOT_ALLOWED, "invalid_request", None);
    }
    if !known || matches!(req.method().as_str(), "OPTIONS" | "TRACE") {
        return next.run(req).await;
    }
    let auth = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split_once(' '))
        .filter(|(scheme, _)| {
            scheme.eq_ignore_ascii_case("bearer")
                && headers.get_all("authorization").iter().count() == 1
        });
    let Some((_, token)) = auth else {
        return reject(StatusCode::UNAUTHORIZED, "invalid_key", None);
    };
    let principal = match keys.authenticate(token) {
        Ok(Some(p)) => p,
        Ok(None) => return reject(StatusCode::UNAUTHORIZED, "invalid_key", None),
        Err(_) => return reject(StatusCode::INTERNAL_SERVER_ERROR, "engine_error", None),
    };
    let shared =
        (path == "/api/requests" || path.starts_with("/api/requests/")) && req.method() != "PATCH";
    if !shared && !principal.operator && (path.starts_with("/api/") || path == "/metrics") {
        return reject(StatusCode::FORBIDDEN, "insufficient_scope", None);
    }
    req.extensions_mut().insert(principal);
    next.run(req).await
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub models: Vec<ModelChoice>,
    pub model: String,
    pub port: u16,
    pub budget: Value,
    pub shutdown_grace_s: f64,
    pub limits: Value,
    pub intake: Value,
    pub queue_timeout_s: Value,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelChoice {
    pub alias: String,
    #[serde(default = "one")]
    pub weight: u64,
}
fn one() -> u64 {
    1
}
fn defaults() -> Value {
    json!({"models":[],"model":"","port":9000,"budget":"auto","shutdown_grace_s":15.0,
 "limits":{"max_active":8,"max_groups":3,"queue_requests":32,"queue_requests_per_client":8,
 "queue_prompt_tokens":131072,"max_padding_percent":25,"comfort_percent":85,"protect_after_bypasses":8,
 "reserve_prompt_tokens":2048,"reserve_output_tokens":512,"chunk_tokens":256,"constrained_chunk_tokens":64},
 "intake":{"body_bytes":4194304,"waiting_bodies":8,"tokenization_jobs":2,"stream_events":64,"stream_bytes":262144},
 "queue_timeout_s":{"interactive":30.0,"normal":120.0,"background":1800.0}})
}
fn assign(dst: &mut Value, path: &str, v: Value) -> Result<(), String> {
    if secret(&v.to_string()) {
        return Err(INVALID.into());
    }
    let mut target = dst;
    for part in path.split('.') {
        target = target.get_mut(part).ok_or_else(|| {
            if path.len() <= 64
                && path
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b"._".contains(&b))
            {
                format!("Unknown setting {path}")
            } else {
                INVALID.to_string()
            }
        })?;
    }
    let valid = match path {
        "models" => v.as_array().is_some_and(|list| {
            list.len() <= 8
                && list.iter().all(|entry| {
                    serde_json::from_value::<ModelChoice>(entry.clone())
                        .is_ok_and(|e| !e.alias.trim().is_empty() && (1..=1000).contains(&e.weight))
                })
        }),
        "model" => v
            .as_str()
            .is_some_and(|s| !s.trim().is_empty() && !s.chars().any(char::is_control)),
        "port" => v.as_u64().is_some_and(|n| (1..=65535).contains(&n)),
        "budget" => {
            let valid_mib = |a: &Value| {
                a.as_u64()
                    .is_some_and(|n| (1024..=u64::MAX / 1048576).contains(&n))
            };
            v == "auto"
                || valid_mib(&v)
                || v.as_object().is_some_and(|obj| {
                    !obj.is_empty()
                        && obj
                            .iter()
                            .all(|(k, n)| valid_name(&k.replace(':', "_")) && valid_mib(n))
                })
        }
        name if name == "shutdown_grace_s" || name.starts_with("queue_timeout_s.") => {
            v.as_f64().is_some_and(|n| n > 0. && n <= 1e9)
        }
        _ if target.is_number() => {
            let max = if path.ends_with("_percent") {
                100
            } else {
                1_000_000_000
            };
            let min = u64::from(path != "limits.max_padding_percent");
            v.as_u64().is_some_and(|n| (min..=max).contains(&n))
        }
        _ => false,
    };
    if !valid {
        return Err(INVALID.into());
    }
    *target = v;
    Ok(())
}
fn layer(dst: &mut Value, src: Value) -> Result<(), String> {
    for (k, v) in src.as_object().ok_or(INVALID)? {
        if matches!(k.as_str(), "limits" | "queue_timeout_s" | "intake") {
            for (name, val) in v.as_object().ok_or(INVALID)? {
                assign(dst, &format!("{k}.{name}"), val.clone())?;
            }
        } else {
            assign(dst, k, v.clone())?
        }
    }
    Ok(())
}
fn file_settings(path: &Path) -> Result<Value, String> {
    let mut config = defaults();
    let raw = match fs::read_to_string(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(config),
        Err(_) => return Err(PRIVATE.into()),
        Ok(data) => data,
    };
    if secret(&raw) {
        return Err(INVALID.into());
    }
    layer(&mut config, toml::from_str(&raw).map_err(|_| INVALID)?)?;
    Ok(config)
}
fn parse_settings(v: Value) -> Result<Settings, String> {
    let settings: Settings = serde_json::from_value(v).map_err(|_| INVALID)?;
    let unique = settings
        .models
        .iter()
        .map(|m| &m.alias)
        .collect::<std::collections::BTreeSet<_>>();
    if unique.len() != settings.models.len() {
        return Err("Duplicate model alias".into());
    }
    if settings.model.is_empty() && settings.models.is_empty() {
        return Err("Choose a model in settings or on the command line.".into());
    }
    Ok(settings)
}
pub fn load_settings(path: &Path, overrides: Value) -> Result<Settings, String> {
    let mut config = file_settings(path)?;
    for (k, v) in std::env::vars_os() {
        let Some(name) = k.to_str().and_then(|k| k.strip_prefix("ENGINE_SETTING_")) else {
            continue;
        };
        let name = name.to_ascii_lowercase().replace("__", ".");
        let raw = v.to_str().ok_or(INVALID)?;
        let value = if name == "models" {
            let mut choices = vec![];
            for part in raw.split(',') {
                let (a, w) = part.split_once('=').unwrap_or((part, "1"));
                choices.push(
                    json!({"alias":a.trim(),"weight":w.trim().parse::<u64>().map_err(|_|INVALID)?}),
                );
            }
            json!(choices)
        } else if name == "model" || raw == "auto" {
            json!(raw)
        } else if name == "budget" && raw.contains('=') {
            let mut table = serde_json::Map::new();
            for pair in raw.split(',') {
                let (k, n) = pair.split_once('=').ok_or(INVALID)?;
                if table
                    .insert(
                        k.trim().into(),
                        json!(n.trim().parse::<u64>().map_err(|_| INVALID)?),
                    )
                    .is_some()
                {
                    return Err(INVALID.into());
                }
            }
            Value::Object(table)
        } else {
            serde_json::from_str(raw).map_err(|_| INVALID)?
        };
        assign(&mut config, &name, value)?;
    }
    layer(&mut config, overrides)?;
    parse_settings(config)
}
pub fn save_settings(path: &Path, changes: Value) -> Result<Settings, String> {
    let _lock = locked(path)?;
    let mut config = file_settings(path)?;
    layer(&mut config, changes)?;
    let settings = parse_settings(config)?;
    let encoded = toml::to_string(&settings).map_err(|_| INVALID)?;
    if secret(&encoded) {
        return Err(INVALID.into());
    }
    atomic(path, encoded.as_bytes())?;
    Ok(settings)
}
