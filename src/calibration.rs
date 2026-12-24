//! Version-one calibration table exchange with the MLX-LM benchmark.
use crate::{
    budgets,
    engine::Backend,
    llama::Runtime,
    memory::{Calibration, Kind, Shape},
    platform::private_file,
    protocol::Model,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, io::Write, path::PathBuf, process::Command};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Point {
    kind: String,
    rows: usize,
    positions: u64,
    chunk_tokens: u64,
    peak: u64,
    #[serde(default)]
    observed: u64,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Table {
    format: u8,
    source: String,
    points: Vec<Point>,
}

fn filename(model: &Model) -> Result<String, String> {
    if !matches!(model.backend.as_str(), "mlx" | "llamacpp") {
        return Err("Unsupported calibration backend".into());
    }
    let safe: String = std::path::Path::new(&model.path)
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("Invalid model path")?
        .chars()
        .take(64)
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let digest = format!(
        "{:x}",
        Sha256::digest(format!("{}\n{}", model.backend, model.path))
    );
    Ok(format!("{safe}-{}-{}.json", model.backend, &digest[..8]))
}

pub fn path(model: &Model) -> Result<PathBuf, String> {
    let data = crate::platform::data_dir();
    Ok(data
        .ok_or("Missing user data directory")?
        .join("calibration")
        .join(filename(model)?))
}

fn machine() -> (String, String) {
    #[cfg(target_os = "macos")]
    {
        let fact = |key: &str| {
            Command::new("/usr/sbin/sysctl")
                .args(["-n", key])
                .output()
                .ok()
                .filter(|out| out.status.success())
                .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "unknown".into())
        };
        (fact("hw.model"), fact("machdep.cpu.brand_string"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let product = fs::read_to_string("/sys/class/dmi/id/product_name").unwrap_or_default();
        let cpu = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let brand = cpu
            .lines()
            .filter_map(|l| l.split_once(':'))
            .find(|(k, _)| k.trim() == "model name")
            .map_or("unknown", |(_, v)| v.trim());
        (
            if product.trim().is_empty() {
                "unknown"
            } else {
                product.trim()
            }
            .into(),
            brand.into(),
        )
    }
}

pub fn source(model: &Model) -> Result<String, String> {
    if model.backend == "llamacpp" {
        let output = Command::new(crate::llama::python())
            .args([
                "-I",
                "-c",
                "from importlib.metadata import version;print(version('llama-cpp-python'))",
            ])
            .output()
            .map_err(|e| e.to_string())?;
        if !output.status.success() {
            return Err("llama-cpp-python unavailable".into());
        }
        let (machine, processor) = machine();
        return Ok(format!(
            "measured on {machine}, {processor}, CPU, llama-cpp-python {}, revision {}",
            String::from_utf8_lossy(&output.stdout).trim(),
            model.revision
        ));
    }
    let out = Command::new(std::env::var_os("MLX_PYTHON").unwrap_or_else(|| "python3".into()))
        .args([
            "-I",
            "-c",
            r#"from importlib.metadata import version
import mlx.core as mx, json
print(json.dumps([mx.default_device()==mx.gpu,version("mlx"),version("mlx-lm")]))"#,
        ])
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err("MLX installation unavailable".into());
    }
    let (gpu, mx, lm): (bool, String, String) =
        serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())?;
    let device = if gpu {
        "default device"
    } else {
        "no supported GPU, so MLX uses the CPU and is slow"
    };
    let (machine, processor) = machine();
    Ok(format!(
        "measured on {machine}, {processor}, {device}; {} backend, mlx {mx}, mlx-lm {lm}; model revision {}",
        model.backend, model.revision
    ))
}

fn parse(bytes: &[u8], expected: &str) -> Result<Calibration, String> {
    let table: Table = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    if table.format != 1 || table.source != expected || table.points.is_empty() {
        return Err("Missing or incompatible calibration".into());
    }
    let mut seen = BTreeSet::new();
    let mut result = Calibration::default();
    for p in table.points {
        let kind = match p.kind.as_str() {
            "prefill" => Kind::Prefill,
            "decode" => Kind::Decode,
            "join" => Kind::Join,
            "remove" => Kind::Remove,
            "finish_prefill" => Kind::Transition,
            _ => return Err("Unknown calibration operation".into()),
        };
        if !seen.insert((p.kind, p.rows, p.positions, p.chunk_tokens)) {
            return Err("Duplicate calibration point".into());
        }
        result.0.push((
            Shape {
                kind,
                rows: p.rows,
                positions: p.positions,
                chunk: p.chunk_tokens,
            },
            p.peak,
        ));
    }
    Ok(result)
}

pub fn find(model: &Model) -> Result<Calibration, String> {
    let bytes = fs::read(path(model)?).map_err(|_| {
        format!(
            "Missing calibration for {}. Calibrate before loading.",
            model.alias
        )
    })?;
    parse(&bytes, &source(model)?)
}

/// Measure a bounded shape on the local model. Measure all named phases, then
/// conservatively charge the largest transient observed to each phase.
pub fn measure(model: &Model, positions: u64, rows: usize, chunk: u64) -> Result<PathBuf, String> {
    measure_with_budget(
        model,
        positions,
        rows,
        chunk,
        budgets::unified(false, None)?,
    )
}
pub fn measure_with_budget(
    model: &Model,
    positions: u64,
    rows: usize,
    chunk: u64,
    budget: u64,
) -> Result<PathBuf, String> {
    let file = path(model)?;
    let source = source(model)?;
    budgets::check_load_peak(model, budget)?;
    let mut device = Runtime::load(model, budget)?;
    if !(1..=32).contains(&rows) || !(8..=device.context()).contains(&positions) || chunk == 0 {
        return Err("Invalid calibration shape".into());
    }
    budgets::warm_up(&mut device, chunk)?;
    let cache = if let Some(n) = device.cells() {
        if positions.saturating_mul(rows as u64) > n {
            return Err("Shape exceeds GGUF cache".into());
        }
        0
    } else {
        positions
            .div_ceil(device.block_tokens())
            .saturating_mul(device.block_tokens())
            .saturating_mul(device.bytes_per_token())
            .saturating_mul(rows as u64)
    };
    let baseline = device.memory().0;
    let pool = crate::memory::Pool {
        budget,
        baseline,
        used: baseline,
        live: 0,
    };
    if pool.peak(cache, 256 * crate::memory::MIB) > budget {
        return Err("Shape exceeds calibration budget".into());
    }
    let text = device.render(&[("user".into(), "Measure peak memory.".into())])?;
    if text.is_empty() {
        return Err("Empty prompt".into());
    }
    let prompt = text
        .into_iter()
        .cycle()
        .take((positions - 4) as usize)
        .collect::<Vec<_>>();
    let mut temporary = 0;
    let mut before = device.memory().0;
    let mut sample = |d: &Runtime| {
        let [after, _, _, peak] = d.measurements();
        temporary = temporary.max(peak.saturating_sub(before.max(after)));
        before = after;
    };
    for i in 0..rows {
        device.insert(0, i as u64, &prompt, 4)?;
        sample(&device);
    }
    let mut decoded = 0;
    for _ in 0..positions.saturating_mul(rows as u64) {
        let out = device.step(0, chunk)?;
        sample(&device);
        decoded += out.iter().filter(|a| !a.tokens.is_empty()).count();
        if decoded >= rows {
            break;
        }
    }
    if decoded < rows {
        return Err("Calibration did not reach decode".into());
    }
    device.remove(0, 0)?;
    sample(&device);
    if rows > 1 {
        device.step(0, chunk)?;
        sample(&device);
    }
    let mut points: Vec<Point> = ["join", "prefill", "finish_prefill", "decode", "remove"]
        .into_iter()
        .map(|kind| {
            let after = rows - usize::from(kind == "remove");
            Point {
                kind: kind.into(),
                rows: after,
                positions: if after == 0 { 0 } else { positions },
                chunk_tokens: chunk,
                peak: temporary,
                observed: 0,
            }
        })
        .collect();
    if let Ok(previous) = fs::read(&file)
        && parse(&previous, &source).is_ok()
    {
        let old: Table = serde_json::from_slice(&previous).map_err(|e| e.to_string())?;
        for p in old.points {
            if let Some(new) = points.iter_mut().find(|q| {
                q.kind == p.kind
                    && q.rows == p.rows
                    && q.positions == p.positions
                    && q.chunk_tokens == p.chunk_tokens
            }) {
                new.peak = new.peak.max(p.peak);
                new.observed = p.observed;
            } else {
                points.push(p);
            }
        }
    }
    let bytes = serde_json::to_vec(&Table {
        format: 1,
        source,
        points,
    })
    .map_err(|e| e.to_string())?;
    fs::create_dir_all(file.parent().unwrap()).map_err(|e| e.to_string())?;
    let temp = file.with_extension(format!("{}.tmp", std::process::id()));
    let mut out = private_file(&temp).map_err(|e| e.to_string())?;
    let result = out
        .write_all(&bytes)
        .and_then(|_| out.sync_all())
        .and_then(|_| fs::rename(&temp, &file));
    if let Err(e) = result {
        let _ = fs::remove_file(temp);
        return Err(e.to_string());
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn compatible_table() {
        let p = json!({"kind":"finish_prefill","rows":2,"positions":256,"chunk_tokens":64,"peak":300,"observed":0});
        let mut t = json!({"source":"abc","format":1,"points":[p]});
        assert_eq!(
            parse(t.to_string().as_bytes(), "abc").unwrap().0[0].0.kind,
            Kind::Transition
        );
        assert!(parse(t.to_string().as_bytes(), "other").is_err());
        for points in [json!([]), json!([p, p]), json!([{"peak":-1}])] {
            t["points"] = points;
            assert!(parse(t.to_string().as_bytes(), "abc").is_err());
        }
    }
    #[test]
    fn observed_is_telemetry_not_the_price() {
        let point = json!({"kind":"decode","rows":2,"positions":256,"chunk_tokens":64,"peak":300,"observed":210});
        let mut t = json!({"source":"abc","format":1,"points":[point]});
        assert_eq!(parse(t.to_string().as_bytes(), "abc").unwrap().0[0].1, 300);
        t["points"][0]["observed"] = json!(-1);
        assert!(parse(t.to_string().as_bytes(), "abc").is_err());
    }

    #[test]
    #[ignore = "requires local Qwen2 MLX_MODEL and MLX_PYTHON"]
    fn measured_table_round_trip() {
        let mut model = Model {
            backend: "mlx".into(),
            alias: format!("test-calibration-{}", std::process::id()),
            revision: "test".into(),
            path: std::env::var("MLX_MODEL").unwrap(),
        };
        model.path = format!("{}/./", model.path);
        assert!(
            !path(&model).unwrap().exists(),
            "refusing to overwrite an existing measurement"
        );
        let file = measure(&model, 512, 2, 256).unwrap();
        let table = find(&model).unwrap();
        assert_eq!(table.0.len(), 5);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(file.metadata().unwrap().permissions().mode() & 0o077, 0);
        }
        model.revision.push('2');
        assert!(find(&model).is_err());
        fs::remove_file(file).unwrap();
    }
    #[test]
    fn alias_is_not_a_path() {
        let mut model = Model {
            backend: "mlx".into(),
            alias: "../x".into(),
            path: "/first/x".into(),
            revision: "test".into(),
        };
        let safe = filename(&model).unwrap();
        assert!(!safe.contains('/'));
        model.alias = ".._x".into();
        assert_eq!(safe, filename(&model).unwrap());
        model.path = "/other/x".into();
        assert_ne!(safe, filename(&model).unwrap());
    }
}
