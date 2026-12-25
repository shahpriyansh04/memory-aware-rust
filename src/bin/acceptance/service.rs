//! Exercise an isolated fake service or an explicitly configured loopback server.
//! No credentials, prompts or responses are written to reports.
use super::*;
use reqwest::blocking::Client;
use std::{io::Write, net::TcpListener, process::Child, thread};

struct Sandbox {
    home: PathBuf,
    child: Option<Child>,
}
impl Drop for Sandbox {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut() {
            #[cfg(unix)]
            if child.try_wait().is_ok_and(|s| s.is_none()) {
                // SAFETY: this is a still-owned child whose PID cannot be reused until wait.
                unsafe {
                    libc::kill(child.id() as libc::pid_t, libc::SIGINT);
                }
                for _ in 0..100 {
                    if child.try_wait().is_ok_and(|s| s.is_some()) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(25));
                }
            }
            let _ = memory_aware::platform::stop(child);
        }
        let _ = fs::remove_dir_all(&self.home);
    }
}
impl Sandbox {
    fn command(&self) -> Result<Command> {
        let mut cmd = Command::new(binary("memory-aware")?);
        for name in [
            "HOME",
            "XDG_DATA_HOME",
            "LOCALAPPDATA",
            "USERPROFILE",
            "ENGINE_FAKE_ROOT",
        ] {
            cmd.env(name, &self.home);
        }
        for (key, _) in env::vars_os() {
            if key.to_string_lossy().starts_with("ENGINE_SETTING_") {
                cmd.env_remove(key);
            }
        }
        Ok(cmd)
    }
    fn key(&self, args: &[&str]) -> Result<String> {
        let out = self.command()?.arg("key").args(args).output()?;
        if !out.status.success() {
            return Err("could not provision temporary service keys".into());
        }
        Ok(String::from_utf8(out.stdout)?.trim().into())
    }
    fn pressure(&self, level: &str) -> Result<()> {
        fs::write(self.home.join("pressure"), level)?;
        Ok(())
    }
}

pub struct Service {
    sandbox: Option<Sandbox>,
    client: Client,
    base: String,
    model: String,
    admin: String,
    keys: [String; 3],
}

impl Service {
    pub fn open(opts: &Options) -> Result<Self> {
        let client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(300))
            .build()?;
        let mut server = if let Some(port) = opts.port {
            let get = |key| {
                env::var(key)
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| format!("missing {key}"))
            };
            Self {
                sandbox: None,
                client,
                base: format!("http://127.0.0.1:{port}"),
                model: opts.model.clone(),
                admin: get("ACCEPT_ADMIN")?,
                keys: [
                    get("ACCEPT_EDITOR")?,
                    get("ACCEPT_CHAT")?,
                    get("ACCEPT_REVIEW")?,
                ],
            }
        } else {
            let home = env::temp_dir().join(format!("acceptance-{:032x}", rand::random::<u128>()));
            let mut dir = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                dir.mode(0o700);
            }
            dir.create(&home)?;
            let mut local = Sandbox { home, child: None };
            local.pressure("normal")?;
            if !local
                .command()?
                .args(["calibrate", "fake"])
                .output()?
                .status
                .success()
            {
                return Err("could not initialize simulated model costs".into());
            }
            let admin = local.key(&["show-admin"])?;
            let keys = [
                local.key(&["create", "editor", "--class", "interactive"])?,
                local.key(&["create", "chat", "--class", "normal"])?,
                local.key(&["create", "review", "--class", "background"])?,
            ];
            let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
            local.child = Some(
                local
                    .command()?
                    .args(["serve", "fake", "--port", &port.to_string()])
                    .spawn()?,
            );
            Self {
                sandbox: Some(local),
                client,
                base: format!("http://127.0.0.1:{port}"),
                model: "fake".into(),
                admin,
                keys,
            }
        };
        if !distinct(&server.admin, &server.keys) {
            return Err("operator and all three client credentials must be distinct".into());
        }
        for _ in 0..300 {
            if let Some(child) = server.sandbox.as_mut().and_then(|s| s.child.as_mut())
                && child.try_wait()?.is_some()
            {
                return Err("isolated service exited during startup".into());
            }
            if server
                .client
                .get(format!("{}/readyz", server.base))
                .timeout(Duration::from_secs(1))
                .send()
                .is_ok_and(|r| r.status().is_success())
            {
                return Ok(server);
            }
            thread::sleep(Duration::from_millis(100));
        }
        Err("service did not become ready".into())
    }
    fn status(&self) -> Result<Value> {
        let data = self
            .client
            .get(format!("{}/api/status", self.base))
            .bearer_auth(&self.admin)
            .timeout(Duration::from_secs(5))
            .send()?
            .error_for_status()?
            .bytes()?;
        Ok(serde_json::from_slice(&data)?)
    }
    pub fn qualified(&self, reference: bool) -> Result<bool> {
        let report = self.status()?;
        let selected = if report["model"] == self.model {
            &report
        } else {
            let Some(v) = report["workers"]
                .as_array()
                .and_then(|a| a.iter().find(|v| v["model"] == self.model))
            else {
                return Ok(false);
            };
            v
        };
        Ok(qualified_model(&self.model, selected, reference))
    }
    fn send(&self, index: usize, stream: bool) -> Result<u64> {
        self.request(index, stream, None)
    }
    fn request(&self, index: usize, stream: bool, id: Option<&str>) -> Result<u64> {
        let body = json!({"model":self.model,"max_tokens":([8,32,64][index]),"temperature":0.0,
            "messages":[{"role":"user","content":"Explain the tradeoffs of caching. ".repeat([1,8,64][index])}],
            "stream":stream});
        let request = self
            .client
            .post(format!("{}/v1/chat/completions", self.base))
            .bearer_auth(&self.keys[index])
            .header("content-type", "application/json")
            .body(body.to_string());
        let text = if let Some(id) = id {
            request.header("x-request-id", id)
        } else {
            request
        }
        .send()?
        .error_for_status()?
        .text()?;
        if stream {
            let mut n = 0;
            let mut done = false;
            for line in text.lines().filter_map(|s| s.strip_prefix("data: ")) {
                if line == "[DONE]" {
                    done = true;
                    break;
                }
                let frame: Value = serde_json::from_str(line)?;
                if frame.get("error").is_some() {
                    return Err("stream returned an error".into());
                }
                if frame["choices"][0]["delta"]["content"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty())
                {
                    n += 1;
                }
            }
            if !done || n == 0 {
                return Err("stream missing text or completion".into());
            }
            Ok(n)
        } else {
            let value: Value = serde_json::from_str(&text)?;
            Ok(value["usage"]["completion_tokens"]
                .as_u64()
                .filter(|&n| n > 0)
                .ok_or("missing completion tokens")?)
        }
    }
    fn mixed(&self) -> Result<()> {
        thread::scope(|scope| -> Result<()> {
            let jobs = [0, 1, 2].map(|index| scope.spawn(move || self.send(index, index == 0)));
            for j in jobs {
                j.join().map_err(|_| "request thread failed")??;
            }
            Ok(())
        })
    }
    fn idle(&self) -> Result<u64> {
        for _ in 0..120 {
            let status = self.status()?;
            if idle(&status) {
                return memory(&status);
            }
            thread::sleep(Duration::from_millis(250));
        }
        Err("outstanding requests, groups or ledger entries after drain".into())
    }
    fn settle(&self) -> Result<u64> {
        let mut values = vec![];
        for _ in 0..12 {
            values.push(self.idle()?);
            thread::sleep(Duration::from_millis(50));
        }
        values.sort_unstable();
        Ok(values[5].midpoint(values[6]))
    }
    pub fn smoke(&self) -> Result<Value> {
        let models = format!("{}/v1/models", self.base);
        let r = self.client.get(&models).send()?;
        if r.status().as_u16() != 401 {
            return Err("model list did not require authentication".into());
        }
        let data: Value = serde_json::from_slice(
            &self
                .client
                .get(models)
                .bearer_auth(&self.keys[0])
                .send()?
                .error_for_status()?
                .bytes()?,
        )?;
        if !data["data"]
            .as_array()
            .is_some_and(|ls| ls.iter().any(|m| m["id"] == self.model))
        {
            return Err("model not advertised".into());
        }
        for (owner, key) in self.keys.iter().enumerate() {
            if self
                .client
                .get(format!("{}/api/status", self.base))
                .bearer_auth(key)
                .send()?
                .status()
                .as_u16()
                != 403
            {
                return Err("client has operator access".into());
            }
            let id = format!("check-{:032x}", rand::random::<u128>());
            self.request(owner, false, Some(&id))?;
            for (index, other) in self.keys.iter().enumerate() {
                let result = self
                    .client
                    .get(format!("{}/api/requests/{id}", self.base))
                    .bearer_auth(other)
                    .send()?;
                if owner == index {
                    let record: Value =
                        serde_json::from_slice(&result.error_for_status()?.bytes()?)?;
                    if record["service_class"] != ["interactive", "normal", "background"][owner] {
                        return Err("incorrect client class".into());
                    }
                } else if result.status().as_u16() != 404 {
                    return Err("request ownership check failed".into());
                }
            }
        }
        self.mixed()?;
        Ok(
            json!({"model":self.model,"streaming":true,"non_streaming":true,"keys_isolated":true,
            "ledger_empty":true,"idle_bytes":self.idle()?}),
        )
    }
    pub fn pressure(&self) -> Result<Value> {
        let Some(local) = &self.sandbox else {
            return Err("pressure injection is limited to an isolated service".into());
        };
        let result = (|| -> Result<()> {
            for (signal, expected) in [
                ("warning", "constrained"),
                ("critical", "critical"),
                ("normal", "ready"),
            ] {
                local.pressure(signal)?;
                let deadline = Instant::now() + Duration::from_secs(20);
                loop {
                    let state = self.status()?;
                    if state["state"] == expected
                        || (signal == "normal" && state["pressure"] == "constrained")
                    {
                        if signal == "normal" && state["state"] != "ready" {
                            // The recovery policy needs an admitted trial request.
                            self.send(0, false)?;
                        } else {
                            break;
                        }
                    }
                    if Instant::now() > deadline {
                        return Err(format!("pressure state {expected} not reached").into());
                    }
                    thread::sleep(Duration::from_millis(150));
                }
                let code = self
                    .client
                    .get(format!("{}/readyz", self.base))
                    .send()?
                    .status();
                if (signal == "critical") != (code.as_u16() == 503) {
                    return Err("readiness did not track pressure".into());
                }
            }
            Ok(())
        })();
        local.pressure("normal")?;
        result?;
        Ok(json!({"simulated":true,"critical_refused":true,"recovered":true}))
    }
    pub fn endurance(&self, seconds: u64, out: &Path) -> Result<Value> {
        self.mixed()?;
        let before = self.settle()?;
        let mut progress = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(out.join(format!("progress-{:016x}.jsonl", rand::random::<u64>())))?;
        let start = Instant::now();
        let wall = std::time::SystemTime::now();
        let mut next = 0;
        let mut batches = 0;
        let mut highest = before;
        while start.elapsed().as_secs() < seconds {
            let step = Instant::now();
            self.mixed()?;
            batches += 1;
            let now = start.elapsed();
            if wall.elapsed()?.abs_diff(now) > Duration::from_secs(5)
                || step.elapsed() > Duration::from_secs(310)
            {
                return Err("clock discontinuity or stalled batch".into());
            }
            if now.as_secs() >= next {
                let snapshot = self.status()?;
                let used = memory(&snapshot)?;
                highest = highest.max(used);
                writeln!(
                    progress,
                    "{}",
                    json!({"elapsed_s":now.as_secs(),"sent":3*batches,"in_use":used,"pressure":snapshot["pressure"]})
                )?;
                progress.flush()?;
                next = now.as_secs() + 60;
            }
            thread::sleep(Duration::from_millis(100));
        }
        let after = self.settle()?;
        let change = (before != 0).then(|| before.abs_diff(after) as f64 * 100. / before as f64);
        Ok(
            json!({"before_bytes":before,"after_bytes":after,"peak_sample_bytes":highest,"change_percent":change,
            "requests":3*batches,"seconds":start.elapsed().as_secs(),"ledger_empty":true,"simulated":self.model=="fake"}),
        )
    }
}
fn idle(s: &Value) -> bool {
    s["groups"].as_array().is_some_and(Vec::is_empty)
        && s["requests"].as_array().is_some_and(Vec::is_empty)
        && s["pools"]
            .as_array()
            .is_some_and(|p| !p.is_empty() && p.iter().all(|m| m["reserved"] == 0))
}
fn memory(s: &Value) -> Result<u64> {
    let pools = s["pools"]
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or("missing pool samples")?;
    let mut total = 0u64;
    for p in pools {
        let value = p["in_use"].as_u64().ok_or("missing measured memory")?;
        if value > p["budget"].as_u64().ok_or("missing budget")? {
            return Err("memory budget exceeded".into());
        }
        if p["kind"] == "cells" {
            continue;
        }
        total = total.checked_add(value).ok_or("invalid memory total")?;
    }
    Ok(total)
}

#[test]
fn requires_empty_ledger_and_observed_pool_bytes() {
    let mut s = json!({"groups":[],"requests":[],"pools":[{"reserved":1,"in_use":10,"budget":20}]});
    assert!(!idle(&s));
    s["pools"][0]["reserved"] = json!(0);
    assert!(idle(&s));
    assert_eq!(memory(&s).unwrap(), 10);
    s["pools"][0]["budget"] = json!(8);
    assert!(memory(&s).is_err());
    assert!(!idle(&json!({})));
}
fn distinct(admin: &str, keys: &[String; 3]) -> bool {
    std::iter::once(admin)
        .chain(keys.iter().map(String::as_str))
        .collect::<std::collections::BTreeSet<_>>()
        .len()
        == 4
}
fn qualified_model(alias: &str, report: &Value, reference: bool) -> bool {
    let Ok(entry) = memory_aware::catalog::lookup(alias) else {
        return false;
    };
    let Some(backend) = report["backend"].as_str() else {
        return false;
    };
    (!reference || (entry.alias == "coder-7b" && backend == "mlx"))
        && entry
            .artifacts
            .get(backend)
            .is_some_and(|a| report["installed_revision"] == a.revision)
}
#[test]
fn evidence_needs_independent_clients_and_pinned_models() {
    assert!(!distinct("root", &["a".into(), "b".into(), "a".into()]));
    assert!(!distinct("root", &["a".into(), "b".into(), "root".into()]));
    let mut report = json!({"backend":"mlx","installed_revision":"local"});
    assert!(!qualified_model("fake-again", &report, false));
    assert!(!qualified_model("coder-7b", &report, true));
    report["installed_revision"] =
        json!(memory_aware::catalog::lookup("coder-7b").unwrap().artifacts["mlx"].revision);
    assert!(qualified_model("coder-7b", &report, true));
}
