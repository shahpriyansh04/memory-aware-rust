//! Pinned public model metadata. Installation is explicit and never runs on worker load.
use crate::protocol::Model;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Read, Write},
    path::Path,
    time::UNIX_EPOCH,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[derive(Deserialize)]
pub struct Entry {
    pub alias: String,
    #[serde(default)]
    other_names: Vec<String>,
    pub artifacts: BTreeMap<String, Artifact>,
    pub default_output_tokens: u64,
    pub max_output_tokens: u64,
    pub temperature: f64,
    pub top_p: f64,
}
#[derive(Deserialize)]
pub struct Artifact {
    pub repository: String,
    pub revision: String,
    pub license: String,
    files: Vec<Shard>,
}
#[derive(Deserialize)]
struct Shard {
    name: String,
    size: u64,
    sha256: String,
}
pub fn entries() -> Vec<Entry> {
    serde_json::from_str(include_str!("models.json")).expect("embedded catalog")
}
pub fn lookup(name: &str) -> Result<Entry> {
    entries()
        .into_iter()
        .find(|e| e.alias == name || e.other_names.iter().any(|x| x == name))
        .ok_or_else(|| "Unknown model. See memory-aware catalog.".into())
}
const META: &str = ".engine-manifest.json";
fn folder(p: &Path) -> Result<()> {
    if !p.exists() {
        fs::create_dir_all(p)?;
    }
    if !p.symlink_metadata()?.is_dir() {
        return Err("Expected a real directory".into());
    }
    Ok(())
}
fn regular(path: &Path) -> io::Result<Option<u64>> {
    let info = match path.symlink_metadata() {
        Ok(info) => info,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    if !info.is_file() {
        return Err(io::Error::other("Expected a regular file"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if info.nlink() != 1 {
            return Err(io::Error::other("Refusing linked model file"));
        }
    }
    Ok(Some(info.len()))
}
fn inspect(dir: &Path, a: &Artifact, partial: bool) -> Result<()> {
    if !dir.symlink_metadata()?.is_dir() {
        return Err("Invalid model directory".into());
    }
    for item in fs::read_dir(dir)? {
        let item = item?;
        let name = item.file_name();
        if name != META
            && !a.files.iter().any(|f| {
                name == f.name.as_str() || partial && name == format!("{}.part", f.name).as_str()
            })
        {
            return Err("Unexpected file in model directory".into());
        }
        regular(&item.path())?;
    }
    Ok(())
}
fn describe(dir: &Path, alias: &str, backend: &str, a: &Artifact) -> Result<Value> {
    inspect(dir, a, false)?;
    let mut files = BTreeMap::new();
    for f in &a.files {
        let info = dir.join(&f.name).symlink_metadata()?;
        if !info.is_file() || info.len() != f.size {
            return Err("Incorrect model file size".into());
        }
        files.insert(&f.name,json!({"size":f.size,"sha256":f.sha256,"mtime_ns":info.modified()?.duration_since(UNIX_EPOCH)?.as_nanos() as u64}));
    }
    Ok(
        json!({"format":1,"alias":alias,"backend":backend,"repository":a.repository,"revision":a.revision,"files":files}),
    )
}
fn valid(dir: &Path, alias: &str, backend: &str, a: &Artifact) -> bool {
    let path = dir.join(META);
    if !path
        .symlink_metadata()
        .is_ok_and(|m| m.is_file() && m.len() < 1048576)
    {
        return false;
    }
    let Ok(expected) = describe(dir, alias, backend, a) else {
        return false;
    };
    fs::read(path)
        .ok()
        .and_then(|s| serde_json::from_slice::<Value>(&s).ok())
        == Some(expected)
}
pub fn resolve(root: &Path, name: &str, backend: &str) -> Result<Model> {
    let e = lookup(name)?;
    let a = e.artifacts.get(backend).ok_or("Unsupported backend")?;
    let dir = root.join(format!("{}.{backend}", e.alias));
    if !valid(&dir, &e.alias, backend, a) {
        return Err(format!(
            "Model missing or damaged. Run memory-aware pull {name} --backend {backend}"
        )
        .into());
    }
    Ok(Model {
        alias: name.into(),
        backend: backend.into(),
        revision: a.revision.clone(),
        path: std::path::absolute(dir)?.to_string_lossy().into_owned(),
    })
}
fn verify(path: &Path, f: &Shard) -> io::Result<bool> {
    if regular(path)? != Some(f.size) {
        return Ok(false);
    }
    let mut src = File::open(path)?;
    let mut hash = Sha256::new();
    let n = io::copy(&mut src, &mut hash)?;
    Ok(n == f.size && format!("{:x}", hash.finalize()) == f.sha256)
}
fn fetch(client: &reqwest::blocking::Client, dir: &Path, a: &Artifact, f: &Shard) -> Result<()> {
    let path = dir.join(&f.name);
    let tmp = dir.join(format!("{}.part", f.name));
    let mut start = regular(&tmp)?.unwrap_or(0);
    if verify(&path, f)? {
        if tmp.exists() {
            fs::remove_file(tmp)?;
        }
        return Ok(());
    }
    if path.exists() {
        fs::remove_file(&path)?;
    }
    if start >= f.size {
        if verify(&tmp, f)? {
            fs::rename(tmp, path)?;
            return Ok(());
        }
        fs::remove_file(&tmp)?;
        start = 0;
    }
    let url = format!(
        "https://huggingface.co/{}/resolve/{}/{}",
        a.repository, a.revision, f.name
    );
    let mut request = client.get(url);
    if start > 0 {
        request = request.header("Range", format!("bytes={start}-"))
    }
    let response = request.send()?.error_for_status()?;
    let append = response.status() == 206;
    if append {
        let expected = format!("bytes {start}-{}/{}", f.size - 1, f.size);
        if response
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            != Some(&expected)
        {
            return Err("Invalid download range".into());
        }
    } else if response.status() != 200 {
        return Err("Unexpected download status".into());
    }
    let remaining = f.size - if append { start } else { 0 };
    let mut out = File::options()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(&tmp)?;
    io::copy(&mut response.take(remaining + 1), &mut out)?;
    out.sync_all()?;
    drop(out);
    if !verify(&tmp, f)? {
        if tmp.metadata()?.len() >= f.size {
            fs::remove_file(&tmp)?;
        }
        return Err(format!("Incomplete or incorrect digest for {}", f.name).into());
    }
    fs::rename(tmp, path)?;
    Ok(())
}
pub fn command(root: &Path, action: &str, name: &str, backend: Option<&str>) -> Result<()> {
    if !matches!(action, "catalog" | "list" | "pull" | "remove") {
        return Err("Unknown catalog action".into());
    }
    if matches!(action, "catalog" | "list") {
        for e in entries() {
            for (b, a) in &e.artifacts {
                if backend.is_some_and(|x| x != b) {
                    continue;
                }
                let dir = root.join(format!("{}.{b}", e.alias));
                if action == "list" && !dir.exists() {
                    continue;
                }
                let status = if !dir.exists() {
                    "missing"
                } else if valid(&dir, &e.alias, b, a) {
                    "ready"
                } else {
                    "damaged"
                };
                println!(
                    "{} {b} {} bytes {} {status}",
                    e.alias,
                    a.files.iter().map(|f| f.size).sum::<u64>(),
                    a.license
                );
            }
        }
        return Ok(());
    }
    let e = lookup(name)?;
    if backend.is_some_and(|b| !e.artifacts.contains_key(b)) {
        return Err("Unknown backend".into());
    }
    folder(root)?;
    let work = root.join(".work");
    folder(&work)?;
    for (b, a) in &e.artifacts {
        if backend.is_some_and(|x| x != b) || action == "pull" && backend.is_none() && b != "mlx" {
            continue;
        }
        let label = format!("{}.{b}", e.alias);
        let dest = root.join(&label);
        let lock_path = work.join(format!("{label}.lock"));
        regular(&lock_path)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(lock_path)?;
        if action == "pull" {
            fs2::FileExt::lock_exclusive(&lock)?;
        } else {
            fs2::FileExt::try_lock_exclusive(&lock)?;
        }
        let tmp = work.join(format!("{label}.partial"));
        if dest.symlink_metadata().is_ok() {
            inspect(&dest, a, false)?;
        }
        if tmp.symlink_metadata().is_ok() {
            inspect(&tmp, a, true)?;
        }
        if action == "remove" {
            if tmp.exists() {
                fs::remove_dir_all(&tmp)?;
            }
            if dest.exists() {
                if !dest.symlink_metadata()?.is_dir() {
                    return Err("Invalid model directory".into());
                }
                let trash = work.join(format!("{label}.removed"));
                fs::rename(dest, &trash)?;
                fs::remove_dir_all(trash)?;
            }
            continue;
        }
        if dest.exists() {
            if valid(&dest, &e.alias, b, a)
                && a.files
                    .iter()
                    .all(|f| verify(&dest.join(&f.name), f).unwrap_or(false))
            {
                continue;
            }
            if tmp.exists() {
                return Err(
                    "Both installation and partial copy exist; inspect before repair".into(),
                );
            }
            fs::rename(&dest, &tmp)?;
        }
        folder(&tmp)?;
        let mut remaining = 0u64;
        for f in &a.files {
            let final_path = tmp.join(&f.name);
            if verify(&final_path, f)? {
                continue;
            }
            let part = tmp.join(format!("{}.part", f.name));
            let have = regular(&part)?.unwrap_or(0);
            let reusable = if have < f.size || verify(&part, f)? {
                have
            } else {
                0
            };
            remaining = remaining.saturating_add(f.size - reusable);
        }
        if remaining > 0 && fs2::available_space(&work)? < remaining.saturating_add(64 << 20) {
            return Err("Insufficient storage".into());
        }
        let client = reqwest::blocking::Client::builder()
            .https_only(true)
            .build()?;
        for f in &a.files {
            fetch(&client, &tmp, a, f)?
        }
        let meta = describe(&tmp, &e.alias, b, a)?;
        let path = tmp.join(META);
        if path.exists() {
            fs::remove_file(&path)?
        }
        let mut out = File::create_new(path)?;
        out.write_all(&serde_json::to_vec(&meta)?)?;
        out.sync_all()?;
        drop(out);
        fs::rename(tmp, dest)?;
    }
    Ok(())
}
/// Match a configured path to a validated installation without exporting the path.
pub fn installed_revision(path: &Path, alias: &str, backend: &str) -> Option<String> {
    let absolute = path.canonicalize().ok()?;
    let m = resolve(absolute.parent()?, alias, backend).ok()?;
    (Path::new(&m.path) == absolute).then_some(m.revision)
}

#[test]
fn pinned_catalog() {
    assert_eq!(lookup("coder").unwrap().alias, "coder-7b");
    assert!(lookup("../x").is_err());
    for e in entries() {
        assert_eq!(e.artifacts.len(), 2);
        for a in e.artifacts.values() {
            assert_eq!(a.revision.len(), 40);
            for f in &a.files {
                assert_eq!(f.sha256.len(), 64);
                assert_eq!(Path::new(&f.name).components().count(), 1)
            }
        }
    }
}

#[cfg(test)]
mod offline {
    use super::*;
    fn sample() -> Artifact {
        Artifact {
            repository: "fixture".into(),
            revision: "1".into(),
            license: "test".into(),
            files: vec![Shard {
                name: "sample.bin".into(),
                size: 3,
                sha256: format!("{:x}", Sha256::digest(b"abc")),
            }],
        }
    }
    fn scratch() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("catalog-{:x}", rand::random::<u128>()));
        fs::create_dir(&dir).unwrap();
        dir
    }
    #[test]
    fn validate_and_resume_offline() {
        let dir = scratch();
        let a = sample();
        let shard = &a.files[0];
        fs::write(dir.join("sample.bin.part"), b"abc").unwrap();
        fetch(&reqwest::blocking::Client::new(), &dir, &a, shard).unwrap();
        let manifest = describe(&dir, "a", "b", &a).unwrap();
        fs::write(dir.join(META), manifest.to_string()).unwrap();
        assert!(valid(&dir, "a", "b", &a));
        assert!(!valid(&dir, "a", "wrong", &a));
        fs::write(dir.join("extra"), b"user").unwrap();
        assert!(!valid(&dir, "a", "b", &a));
        fs::write(dir.join("sample.bin"), b"abd").unwrap();
        assert!(!verify(&dir.join("sample.bin"), shard).unwrap());
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn removal_preserves_unknown_files() {
        let root = scratch();
        let model = root.join("coder-7b.mlx");
        fs::create_dir(&model).unwrap();
        fs::write(model.join("notes"), b"user").unwrap();
        assert!(command(&root, "remove", "coder", Some("mlx")).is_err());
        assert!(model.join("notes").exists());
        assert!(command(&root, "typo", "coder", None).is_err());
        fs::remove_dir_all(root).unwrap();
    }
    #[cfg(unix)]
    #[test]
    fn linked_partial_is_refused() {
        let root = scratch();
        let dir = root.join("model");
        fs::create_dir(&dir).unwrap();
        let target = root.join("keep");
        fs::write(&target, b"abc").unwrap();
        fs::hard_link(&target, dir.join("sample.bin.part")).unwrap();
        assert!(inspect(&dir, &sample(), true).is_err());
        fs::remove_file(dir.join("sample.bin.part")).unwrap();
        std::os::unix::fs::symlink(&target, dir.join("sample.bin")).unwrap();
        assert!(inspect(&dir, &sample(), false).is_err());
        assert_eq!(fs::read(target).unwrap(), b"abc");
        fs::remove_dir_all(root).unwrap();
    }
}
