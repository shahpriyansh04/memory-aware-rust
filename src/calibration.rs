//! Version-one calibration table exchange with the MLX-LM benchmark.
use crate::{
    budgets,
    engine::Backend,
    llama::Runtime,
    memory::{Calibration, Kind, MIB, Shape},
    platform::private_file,
    protocol::Model,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::PathBuf,
    process::Command,
};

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

impl Point {
    fn shape(&self) -> Option<(Shape, u64)> {
        let kind = match self.kind.as_str() {
            "prefill" => Kind::Prefill,
            "decode" => Kind::Decode,
            "join" => Kind::Join,
            "remove" => Kind::Remove,
            "finish_prefill" => Kind::Transition,
            _ => return None,
        };
        let shape = Shape {
            kind,
            rows: self.rows,
            positions: self.positions,
            chunk: self.chunk_tokens,
        };
        Some((shape, self.peak))
    }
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

pub fn parse_table(bytes: &[u8]) -> Result<Calibration, String> {
    let table: Table = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    parse(bytes, &table.source)
}
fn parse(bytes: &[u8], expected: &str) -> Result<Calibration, String> {
    let table: Table = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    if table.format != 1 || table.source != expected || table.points.is_empty() {
        return Err("Missing or incompatible calibration".into());
    }
    let mut seen = BTreeSet::new();
    let mut result = Calibration::default();
    for p in table.points {
        let shape = p.shape().ok_or("Unknown calibration operation")?;
        if !seen.insert((p.kind, p.rows, p.positions, p.chunk_tokens)) {
            return Err("Duplicate calibration point".into());
        }
        result.0.push(shape);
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
    let budget = budgets::unified(false, None)?;
    measure_with_budget(model, positions, rows, chunk, budget)
}
pub fn measure_with_budget(
    model: &Model,
    positions: u64,
    rows: usize,
    chunk: u64,
    budget: u64,
) -> Result<PathBuf, String> {
    let mut bench = Bench::open(model, chunk, budget)?;
    if !(1..=32).contains(&rows) || !(8..=bench.device.context()).contains(&positions) {
        return Err("Invalid calibration shape".into());
    }
    if !bench.fits(rows, positions, 0) {
        return Err("Shape exceeds calibration budget".into());
    }
    bench.record(rows, positions)?;
    Ok(bench.file)
}

/// Everything a service with these limits and this budget can be asked to run. Sizes already in
/// the table are skipped, so an interrupted call can be repeated.
pub fn measure_service(
    model: &Model,
    max_active: usize,
    reserve: u64,
    chunk: u64,
    budget: u64,
) -> Result<PathBuf, String> {
    let mut bench = Bench::open(model, chunk, budget)?;
    let (block, context) = (bench.grain(), bench.device.context());
    bench.run(&service_shapes(block, context, reserve, max_active))?;
    // Doubling lengths leave a gap: a row may fit while the next measured size does not.
    let mut edges = vec![];
    for rows in doubling(max_active.clamp(1, 32)) {
        let longest = |fits: &dyn Fn(u64) -> bool| {
            std::iter::once(context)
                .chain((1..=context / block).rev().map(|n| n * block))
                .find(|&positions| fits(positions))
                .unwrap_or(0)
        };
        let possible = longest(&|n| bench.fits(rows, n, bench.expected(rows, n)));
        let served = longest(&|n| {
            bench
                .price(rows, n)
                .is_some_and(|temporary| bench.fits(rows, n, temporary))
        });
        if possible - served > served / 16 {
            edges.push((possible, rows));
        }
    }
    bench.run(&edges)?;
    if bench.points.is_empty() {
        return Err("No request size fits the calibration budget".into());
    }
    Ok(bench.file)
}

/// Measure the given (positions, rows) and leave the user's own table alone.
pub fn measure_shapes(
    model: &Model,
    shapes: &[(u64, usize)],
    chunk: u64,
    budget: u64,
    file: PathBuf,
) -> Result<(), String> {
    let mut bench = Bench::open_at(model, chunk, budget, file)?;
    bench.run(shapes)
}

/// Row lengths that double up to the full context, and the interactive reserve.
fn service_shapes(block: u64, context: u64, reserve: u64, max_active: usize) -> Vec<(u64, usize)> {
    let mut lengths = BTreeSet::from([context]);
    lengths.extend(
        std::iter::successors(Some(2 * block), |n| n.checked_mul(2)).take_while(|&n| n < context),
    );
    if reserve <= context {
        lengths.insert(reserve.div_ceil(block).saturating_mul(block).min(context));
    }
    lengths
        .into_iter()
        .flat_map(|n| doubling(max_active.clamp(1, 32)).map(move |rows| (n, rows)))
        .collect()
}
fn doubling(most: usize) -> impl Iterator<Item = usize> {
    std::iter::successors(Some(1), |n| Some(n * 2))
        .take_while(move |&n| n < most)
        .chain([most])
}

/// The long row starts to write this many positions before a new cache block begins.
const LEAD: u64 = 16;
/// Reply limit of the long row, enough for all rows to write in that new block.
const REPLY: u64 = 40;
/// Reply tokens of the long row when a short one is canceled.
const REMOVE_AFTER: usize = 20;
/// Full chunks that all rows read together.
const SHARED_STEPS: u64 = 2;
type Peaks = BTreeMap<&'static str, u64>;

/// The step at which each row joins, and its prompt length. The long row is first.
fn joins(rows: usize, prompt: u64, chunk: u64) -> Vec<(u64, u64)> {
    let last = prompt.div_ceil(chunk);
    let others = (1..rows as u64).map(|number| {
        let at = last.saturating_sub(SHARED_STEPS + rows as u64 - 1 - number);
        // Stops one chunk after the long row, and not at the same position as its neighbours.
        let length = ((last - at + 1) * chunk).saturating_sub(number);
        (at, length.min(prompt).max(1))
    });
    std::iter::once((0, prompt)).chain(others).collect()
}

/// The loaded, warm and idle model, and the table that grows.
struct Bench {
    device: Runtime,
    source: String,
    file: PathBuf,
    points: Vec<Point>,
    prompt: Vec<u32>,
    pool: crate::memory::Pool,
    chunk: u64,
}
impl Bench {
    fn open(model: &Model, chunk: u64, budget: u64) -> Result<Self, String> {
        Self::open_at(model, chunk, budget, path(model)?)
    }
    fn open_at(model: &Model, chunk: u64, budget: u64, file: PathBuf) -> Result<Self, String> {
        if chunk == 0 {
            return Err("Invalid calibration shape".into());
        }
        let source = source(model)?;
        budgets::check_load_peak(model, budget)?;
        let mut device = Runtime::load(model, budget)?;
        budgets::warm_up(&mut device, chunk)?;
        let prompt = device.render(&[("user".into(), "Measure peak memory.".into())])?;
        if prompt.is_empty() {
            return Err("Empty prompt".into());
        }
        let baseline = device.memory().0;
        let points = match fs::read(&file) {
            Ok(bytes) if parse(&bytes, &source).is_ok() => {
                serde_json::from_slice::<Table>(&bytes)
                    .map_err(|e| e.to_string())?
                    .points
            }
            _ => vec![],
        };
        Ok(Self {
            device,
            source,
            file,
            points,
            prompt,
            pool: crate::memory::Pool {
                budget,
                baseline,
                used: baseline,
                live: 0,
            },
            chunk,
        })
    }
    /// Sizes are measured in multiples of this. Cells have no blocks.
    fn grain(&self) -> u64 {
        if self.device.cells().is_some() {
            256
        } else {
            self.device.block_tokens()
        }
    }
    fn fits(&self, rows: usize, positions: u64, temporary: u64) -> bool {
        let count = positions.saturating_mul(rows as u64);
        let temporary = temporary.max(256 * MIB);
        match self.device.cells() {
            Some(cells) => count <= cells && self.pool.peak(0, temporary) <= self.pool.budget,
            None => {
                let block = self.device.block_tokens();
                let cache = positions
                    .div_ceil(block)
                    .saturating_mul(block)
                    .saturating_mul(self.device.bytes_per_token())
                    .saturating_mul(rows as u64);
                self.pool.peak(cache, temporary) <= self.pool.budget
            }
        }
    }
    /// Highest measured peak among sizes that this one covers, with the usual reserve.
    fn at_least(&self, rows: usize, positions: u64) -> u64 {
        self.points
            .iter()
            .filter(|p| p.rows <= rows && p.positions <= positions)
            .map(|p| p.peak.saturating_mul(6) / 5)
            .max()
            .unwrap_or(0)
    }
    /// A guess: temporary memory grows with the size of the group, from the largest measured.
    fn expected(&self, rows: usize, positions: u64) -> u64 {
        let area = |p: &Point| p.rows as u128 * p.positions as u128;
        self.points
            .iter()
            .filter(|p| p.rows > 0 && p.rows <= rows && p.positions <= positions)
            .max_by_key(|p| (area(p), p.peak))
            .map_or(0, |p| {
                let grown = p.peak as u128 * rows as u128 * positions as u128 * 6;
                (grown / (area(p) * 5)).min(u64::MAX as u128) as u64
            })
    }
    fn price(&self, rows: usize, positions: u64) -> Option<u64> {
        let table = Calibration(self.points.iter().filter_map(Point::shape).collect());
        let kinds = [Kind::Join, Kind::Prefill, Kind::Transition, Kind::Decode];
        kinds.into_iter().try_fold(0, |highest: u64, kind| {
            let shape = Shape {
                kind,
                rows,
                positions,
                chunk: self.chunk,
            };
            Some(highest.max(table.transient(shape)?))
        })
    }
    fn is_known(&self, rows: usize, positions: u64) -> bool {
        self.points.iter().any(|p| {
            (p.kind.as_str(), p.rows, p.positions, p.chunk_tokens)
                == ("decode", rows, positions, self.chunk)
        })
    }
    fn run(&mut self, shapes: &[(u64, usize)]) -> Result<(), String> {
        for (i, &(positions, rows)) in shapes.iter().enumerate() {
            let known = self.is_known(rows, positions);
            if known || !self.fits(rows, positions, self.at_least(rows, positions)) {
                continue;
            }
            eprintln!(
                "measuring memory: {rows} rows, {positions} positions ({} of {})",
                i + 1,
                shapes.len()
            );
            self.record(rows, positions)?;
        }
        Ok(())
    }
    fn record(&mut self, rows: usize, positions: u64) -> Result<(), String> {
        let peaks = match self.observe(rows, positions) {
            Ok(peaks) => peaks,
            // This size does not fit. Smaller ones and other numbers of rows still may.
            Err(e) if crate::engine::out_of_memory(&e) && self.device.is_alive() => return Ok(()),
            Err(e) => return Err(e),
        };
        for (kind, peak) in peaks {
            // A removal is priced by the rows that stay.
            match (kind, rows - 1) {
                ("remove", 0) => self.note(kind, 0, 0, peak),
                ("remove", left) => self.note(kind, left, positions, peak),
                _ => self.note(kind, rows, positions, peak),
            }
        }
        self.save()
    }
    fn note(&mut self, kind: &str, rows: usize, positions: u64, peak: u64) {
        let new = Point {
            kind: kind.into(),
            rows,
            positions,
            chunk_tokens: self.chunk,
            peak,
            observed: 0,
        };
        if let Some(old) = self.points.iter_mut().find(|q| {
            q.kind == new.kind
                && q.rows == new.rows
                && q.positions == new.positions
                && q.chunk_tokens == new.chunk_tokens
        }) {
            old.peak = old.peak.max(peak);
        } else {
            self.points.push(new);
        }
    }
    /// Run one group of this size and leave the device idle again. Gives the highest temporary
    /// memory of each operation, measured with all rows present.
    fn observe(&mut self, rows: usize, positions: u64) -> Result<Peaks, String> {
        let (block, context) = (self.grain(), self.device.context());
        let lead = if self.device.cells().is_some() {
            REPLY
        } else {
            LEAD
        };
        // Entering the block after the last one needs a little more than this size ever will.
        // Where the context ends first, a second pass enters the last block instead.
        let first = positions.saturating_sub(lead);
        let mut prompts = vec![first];
        if first + REPLY > context {
            prompts.push(positions.saturating_sub(block + LEAD));
        }
        let mut peaks = Peaks::new();
        for prompt in prompts.into_iter().filter(|&n| n > 0) {
            let done = self.run_group(rows, prompt, context, &mut peaks);
            let ids: Vec<_> = (0..rows as u64).collect();
            let _ = self.device.destroy(0, &ids);
            self.device.release_unused()?;
            done?;
        }
        Ok(peaks)
    }
    fn run_group(
        &mut self,
        rows: usize,
        prompt: u64,
        context: u64,
        peaks: &mut Peaks,
    ) -> Result<(), String> {
        let (device, chunk, text) = (&mut self.device, self.chunk, &self.prompt);
        let mut before = device.memory().0;
        // The highest of all operations since the last note, as each one starts a new peak.
        let mut highest = 0;
        let mut note = |device: &Runtime, highest: &mut u64, kinds: &[&'static str]| {
            let after = device.memory().0;
            let temporary = highest.saturating_sub(before.max(after));
            for &kind in kinds {
                let peak = peaks.entry(kind).or_insert(0);
                *peak = temporary.max(*peak);
            }
            (before, *highest) = (after, 0);
        };
        let reply = REPLY.min(context - prompt);
        let mut joins = joins(rows, prompt, chunk);
        let mut left = BTreeMap::<u64, u64>::new();
        let (mut finishing, mut ended, mut step, mut written) = (false, false, 0, 0);
        while !ended {
            let mut joined = false;
            while left.len() < rows && joins[left.len()].0 <= step {
                let id = left.len() as u64;
                let length = joins[left.len()].1;
                // The others write longer, so the long row leaves a group behind.
                let limit = if id == 0 {
                    reply
                } else {
                    (2 * REPLY).min(context - length)
                };
                let tokens = text.iter().copied().cycle();
                let tokens: Vec<_> = tokens.take(length as usize).collect();
                device.insert(0, id, &tokens, limit)?;
                highest = highest.max(device.peak_seen());
                left.insert(id, length);
                joined = true;
            }
            let reading = left.values().any(|&n| n > 0);
            let result = device.step(0, chunk)?;
            highest = highest.max(device.peak_seen());
            let mut finished = false;
            for row in result {
                let pending = left.get_mut(&row.id).ok_or("Unexpected row")?;
                *pending = pending.saturating_sub(row.consumed);
                finished |= row.consumed > 0 && *pending == 0;
                if row.id == 0 {
                    written += row.tokens.len();
                    ended = row.finish.is_some();
                }
            }
            if ended {
                device.remove(0, 0)?;
                highest = highest.max(device.peak_seen());
            }
            let mut kinds = vec![];
            if left.len() == rows {
                // A row starts to write in the step after its last prompt token.
                kinds.push(if reading { "prefill" } else { "decode" });
                kinds.extend(joined.then_some("join"));
                kinds.extend((finished || finishing).then_some("finish_prefill"));
                // The longest row costs most to take away, also when it is canceled.
                kinds.extend(ended.then_some("remove"));
            }
            note(device, &mut highest, &kinds);
            finishing = finished;
            step += 1;
            if written == REMOVE_AFTER && rows > 1 {
                let id = rows as u64 - 1;
                device.remove(0, id)?;
                highest = highest.max(device.peak_seen());
                // Some of the work waits until the group runs again.
                device.step(0, chunk)?;
                highest = highest.max(device.peak_seen());
                note(device, &mut highest, &["remove"]);
                // It joins again in the next step.
                joins[rows - 1] = (step, prompt.min(chunk));
                left.remove(&id);
                written += 1;
            }
        }
        Ok(())
    }
    fn save(&self) -> Result<(), String> {
        let bytes = serde_json::to_vec(&json!({
            "format": 1, "source": self.source, "points": self.points,
        }))
        .map_err(|e| e.to_string())?;
        let folder = self.file.parent().ok_or("Invalid calibration file")?;
        fs::create_dir_all(folder).map_err(|e| e.to_string())?;
        let temp = self
            .file
            .with_extension(format!("{}.tmp", std::process::id()));
        let mut out = private_file(&temp).map_err(|e| e.to_string())?;
        let result = out
            .write_all(&bytes)
            .and_then(|_| out.sync_all())
            .and_then(|_| fs::rename(&temp, &self.file));
        if let Err(e) = result {
            let _ = fs::remove_file(temp);
            return Err(e.to_string());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_service_needs_doubling_lengths_and_the_reserve() {
        let shapes = service_shapes(256, 9216, 2560, 8);
        let lengths = [512, 1024, 2048, 2560, 4096, 8192, 9216];
        let wanted: Vec<_> = lengths
            .iter()
            .flat_map(|&n| [1, 2, 4, 8].map(|rows| (n, rows)))
            .collect();
        assert_eq!(shapes, wanted);
        assert_eq!(doubling(6).collect::<Vec<_>>(), [1, 2, 4, 6]);
        assert_eq!(service_shapes(256, 2048, 2560, 1).last(), Some(&(2048, 1)));
    }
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
