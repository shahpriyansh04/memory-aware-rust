//! Evaluate paired measurements from proof. Reference conditions require attestation:
//! --reference confirms M4 MacBook Air 16GB, default 7B revision, Metal and identical conditions.
use memory_aware::bench::generate;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{self, BufRead},
};

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    (values[mid] + values[(values.len() - 1) / 2]) / 2.
}

fn evaluate(rows: &[Value], reference: bool) -> Result<Value, String> {
    let first = rows.first().ok_or("empty input")?;
    if first["arch"] != "aarch64" || first["os"] != "macos" || !reference {
        return Err("reference hardware, model and conditions must be confirmed".into());
    }
    let mut pairs = BTreeMap::new();
    let n = rows.len() / 9;
    if n < 5 || n * 9 != rows.len() {
        return Err("need at least five complete paired runs on all three traces".into());
    }
    let mut traces = BTreeMap::new();
    for trace in ["mixed", "padding-heavy", "uniform"] {
        let mut requests = generate(trace, 951)?.requests;
        requests.sort_by(|a, b| a.at_s.total_cmp(&b.at_s));
        // Compare the trace as persisted, including the JSON floating point round trip.
        let serialized = serde_json::to_string(&requests).map_err(|e| e.to_string())?;
        traces.insert(
            trace,
            serde_json::from_str::<Value>(&serialized).map_err(|e| e.to_string())?,
        );
    }
    for row in rows {
        let trace = row["trace"].as_str().ok_or("missing trace")?;
        let target = row["target"].as_str().ok_or("missing target")?;
        let run = row["run"].as_u64().ok_or("missing index")? as usize;
        if run >= n
            || !matches!(target, "engine" | "fifo" | "mlx_lm")
            || !row["model"].is_string()
            || row["model"] != first["model"]
            || row["arch"] != first["arch"]
            || row["os"] != first["os"]
            || traces.get(trace) != Some(&row["requests"])
        {
            return Err("inconsistent conditions or requests".into());
        }
        let results = row["results"].as_array().ok_or("missing timings")?;
        let requests = row["requests"].as_array().ok_or("missing requests")?;
        if results.len() != requests.len()
            || results.iter().zip(requests).any(|(r, q)| {
                r["status"] != "length"
                    || r["output"].as_array().map(Vec::len)
                        != q["max_output_tokens"].as_u64().map(|v| v as usize)
            })
        {
            return Ok(
                json!({"verdict":"fail","reason":"incomplete workload","trace":trace,"run":run,"target":target}),
            );
        }
        if pairs.insert((trace, target, run), row).is_some() {
            return Err("duplicate run".into());
        }
    }
    let mut criteria = vec![];
    let mut passed = true;
    for (trace, metric, baseline, limit) in [
        ("mixed", "interactive_p95_s", "fifo", 0.75),
        ("mixed", "interactive_p95_s", "mlx_lm", 0.90),
        ("mixed", "interactive_p95_s", "absolute", 5.0),
        ("mixed", "review_s", "mlx_lm", 1.3),
        ("uniform", "tokens_s", "fifo", 0.95),
        ("uniform", "tokens_s", "mlx_lm", 0.95),
        ("padding-heavy", "peak_bytes", "fifo", 0.85),
    ] {
        let mut values = vec![];
        for run in 0..n {
            let get = |name: &str| {
                pairs
                    .get(&(trace, name, run))
                    .and_then(|v| v[metric].as_f64())
                    .filter(|x| *x > 0.)
                    .ok_or("missing pair or invalid metric")
            };
            let divisor = if baseline == "absolute" {
                1.
            } else {
                get(baseline)?
            };
            values.push(get("engine")? / divisor);
        }
        let value = median(values);
        let ok = if metric == "tokens_s" {
            value >= limit
        } else {
            value <= limit
        };
        passed &= ok;
        criteria.push(json!({"trace":trace,"metric":metric,"baseline":baseline,"median":value,"limit":limit,"passed":ok}));
    }
    Ok(json!({"verdict":if passed{"pass"}else{"fail"},"criteria":criteria}))
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rows = io::stdin()
        .lock()
        .lines()
        .map(|line| -> Result<Value, Box<dyn std::error::Error>> {
            Ok(serde_json::from_str(&line?)?)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let result = evaluate(
        &rows,
        std::env::args().nth(1).as_deref() == Some("--reference"),
    )
    .unwrap_or_else(|reason| json!({"verdict":"not evaluable","reason":reason}));
    println!("{result}");
    if result["verdict"] != "pass" {
        std::process::exit(1)
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn evaluates_paired_runs_and_rejects_failed_requests() {
        let mut rows = Vec::new();
        for name in ["mixed", "uniform", "padding-heavy"] {
            let mut requests = generate(name, 951).unwrap().requests;
            requests.sort_by(|a, b| a.at_s.total_cmp(&b.at_s));
            let results = requests
                .iter()
                .map(|r| json!({"status":"length","output":vec![0;r.max_output_tokens as usize]}))
                .collect::<Vec<_>>();
            for run in 0..5 {
                for target in ["engine", "fifo", "mlx_lm"] {
                    let metric = if target == "engine" { 1 } else { 2 };
                    let row = json!({"arch":"aarch64","os":"macos","trace":name,"model":"fixture","target":target,"run":run,"requests":requests,"results":results,"interactive_p95_s":metric,"review_s":metric,"tokens_s":1,"peak_bytes":metric});
                    rows.push(serde_json::from_str(&row.to_string()).unwrap());
                }
            }
        }
        assert_eq!(evaluate(&rows, true).unwrap()["verdict"], "pass");
        rows[0]["results"][0]["status"] = json!("failed_device");
        assert_eq!(evaluate(&rows, true).unwrap()["verdict"], "fail");
    }
    #[test]
    fn paired_medians() {
        assert_eq!(median(vec![2., 3., 1., 100.]), 2.5);
        assert_eq!(median(vec![3., 2., 1.]), 2.);
    }
    #[test]
    fn rejects_small_or_unconfirmed_runs() {
        assert!(evaluate(&[json!({"arch":"aarch64","os":"macos"})], true).is_err());
        assert!(evaluate(&[json!({"arch":"aarch64","os":"macos"})], false).is_err());
    }
}
