//! Divide the spare capacity after every model's minimum has been funded.
use super::*;
use crate::{budgets::Budgets, memory::MIB};
#[derive(Clone, Debug)]
pub struct Allocation {
    pub minimum: Vec<u64>,
    pub weights: Vec<u64>,
    pub total: u64,
    pub gpu_host: Option<u64>,
    pub simulated: bool,
    pub generation: u64,
}
impl Allocation {
    pub fn shares(&self, total: u64) -> Result<Vec<u64>, String> {
        let sum = self
            .minimum
            .iter()
            .try_fold(0u64, |a, b| a.checked_add(*b))
            .ok_or("Capacity overflow")?;
        let count = self.weights.len();
        if count == 0
            || count != self.minimum.len()
            || count > 8
            || self.weights.iter().any(|w| !(1..=1000).contains(w))
        {
            return Err("Invalid model weights".into());
        }
        let scale = self.weights.iter().sum::<u64>();
        if sum > total {
            let grouped = |n: u64| {
                let n = n.div_ceil(MIB).to_string();
                n.chars().enumerate().fold(String::new(), |mut s, (i, c)| {
                    if i > 0 && (n.len() - i).is_multiple_of(3) {
                        s.push(',')
                    }
                    s.push(c);
                    s
                })
            };
            return Err(format!(
                "These models need at least {} MiB. The budget is {} MiB.",
                grouped(sum),
                grouped(total)
            ));
        }
        let mut shares: Vec<u64> = self
            .minimum
            .iter()
            .zip(&self.weights)
            .map(|(m, w)| m + ((total - sum) as u128 * (*w as u128) / scale as u128) as u64)
            .collect();
        let unused = total - shares.iter().sum::<u64>();
        shares[0] += unused;
        Ok(shares)
    }
    fn share(&self, _i: usize, amount: u64) -> Budgets {
        if let Some(host) = self.gpu_host {
            [
                ("gpu:0".into(), amount),
                ("host".into(), host / self.weights.len() as u64),
            ]
            .into()
        } else {
            [("unified".into(), amount)].into()
        }
    }
}
pub(super) struct Fleet {
    pub(super) workers: Vec<Dispatcher>,
    plan: tokio::sync::Mutex<Allocation>,
}
impl Dispatcher {
    pub fn fleet(binary: std::path::PathBuf, loads: Vec<Message>, plan: Allocation) -> Self {
        let registry = crate::operator::Registry::default();
        let mut workers = vec![];
        let mut aliases = vec![];
        let mut previous: Option<Dispatcher> = None;
        for load in loads {
            let Message::Load { model, limits, .. } = &load else {
                unreachable!()
            };
            aliases.push(model.alias.clone());
            let binary = binary.clone();
            let prior = previous.take();
            let worker = Self::spawn(
                vec![model.alias.clone()],
                limits["intake"].clone(),
                "loading".into(),
                registry.clone(),
                move || {
                    if let Some(prior) = prior {
                        while prior.state() == "loading" {
                            std::thread::sleep(Duration::from_millis(10));
                        }
                    }
                    Supervisor::start(binary, load)
                },
            );
            previous = Some(worker.clone());
            workers.push(worker);
        }
        let mut root = workers[0].clone();
        root.models = aliases;
        root.fleet = Some(Arc::new(Fleet {
            workers,
            plan: tokio::sync::Mutex::new(plan),
        }));
        root
    }
    pub fn select(&self, model: &str) -> Option<Self> {
        match &self.fleet {
            Some(f) => f.workers.iter().find(|w| w.models[0] == model).cloned(),
            None => self.models.iter().any(|m| m == model).then(|| self.clone()),
        }
    }
    pub async fn status(&self) -> Result<Value, String> {
        let Some(f) = &self.fleet else {
            return self.local_status().await;
        };
        let plan = f.plan.lock().await;
        let shares = if f.workers.len() == 1 {
            vec![plan.total]
        } else {
            plan.shares(plan.total)?
        };
        let mut reports = vec![];
        let mut groups = vec![];
        let mut requests = vec![];
        let mut pool = json!({"id":if plan.gpu_host.is_some(){"gpu:0"}else{"unified"},"kind":if plan.gpu_host.is_some(){"device"}else{"unified"},"budget":plan.total});
        for (i, w) in f.workers.iter().enumerate() {
            let mut v = w
                .local_status()
                .await
                .unwrap_or_else(|_| json!({"state":"unavailable","model":w.models[0]}));
            v["share"] = json!(plan.share(i, shares[i]));
            for key in ["in_use", "reserved", "baseline", "projected_peak"] {
                pool[key] = match (pool[key].as_u64(), v["pools"][0][key].as_u64()) {
                    (None, Some(n)) if i == 0 => json!(n),
                    (Some(a), Some(b)) => json!(a.saturating_add(b)),
                    _ => Value::Null,
                };
            }
            for key in ["available", "total"] {
                if !v["pools"][0][key].is_null() {
                    pool[key] = v["pools"][0][key].clone()
                }
            }
            for key in ["groups", "requests"] {
                for row in v[key].as_array_mut().into_iter().flatten() {
                    row["model"] = json!(w.models[0]);
                    let field = if key == "groups" { "id" } else { "group_id" };
                    if f.workers.len() > 1
                        && let Some(id) = row[field].as_u64()
                    {
                        row[field] = json!(id * 8 + i as u64)
                    }
                    if key == "groups" {
                        groups.push(row.clone())
                    } else {
                        requests.push(row.clone())
                    }
                }
            }
            reports.push(v);
        }
        let mut out = reports[0].clone();
        let mut pools = vec![pool];
        for (i, v) in reports.iter().enumerate() {
            for cell in v["pools"].as_array().into_iter().flatten().skip(1) {
                let mut item = cell.clone();
                if reports.len() > 1 {
                    item["id"] = json!(format!("cells:{i}"));
                }
                pools.push(item);
            }
        }
        if let Some(b) = plan.gpu_host {
            pools.push(json!({"id":"host","kind":"host","budget":b,"in_use":null}))
        }
        out["pools"] = json!(pools);
        out["state"] = json!(self.state());
        out["generation"] = json!(plan.generation);
        if reports.len() > 1 {
            out["workers"] = json!(reports);
            out["model"] = Value::Null;
            out["requests"] = json!(requests);
            out["groups"] = json!(groups);
        } else {
            out["workers"] = json!([])
        }
        Ok(out)
    }
}
impl Dispatcher {
    pub async fn group_action(&self, id: u64, version: u64, pause: bool) -> Result<(), String> {
        let (w, group_id) = match &self.fleet {
            Some(f) if f.workers.len() > 1 => (
                f.workers
                    .get((id % 8) as usize)
                    .ok_or("request_not_found")?,
                id / 8,
            ),
            _ => (self, id),
        };
        let call_id = unique();
        let cmd = if pause {
            Message::PauseGroup {
                call_id,
                group_id,
                version,
            }
        } else {
            Message::ResumeGroup {
                call_id,
                group_id,
                version,
            }
        };
        w.checked(cmd).await.map(|_| ())
    }
    pub async fn checked(&self, msg: Message) -> Result<Message, String> {
        match self.control(msg).await? {
            Message::Reply { error: Some(e), .. } => Err(e),
            v @ Message::Reply { .. } => Ok(v),
            _ => Err("invalid_state".into()),
        }
    }
    async fn change_share(
        &self,
        amount: u64,
        generation: u64,
        apply: bool,
    ) -> Result<Message, String> {
        let budgets = [("unified".into(), amount)].into();
        let call_id = unique();
        let cmd = if apply {
            Message::ApplyBudget {
                budgets,
                call_id,
                generation,
            }
        } else {
            Message::PreviewBudget {
                budgets,
                call_id,
                generation,
            }
        };
        self.control(cmd).await
    }
    pub async fn budget_action(
        &self,
        generation: u64,
        amount: u64,
        apply: bool,
    ) -> Result<Value, String> {
        self.detailed_budget(generation, amount, apply)
            .await
            .map_err(|(code, _)| code)
    }
    pub async fn detailed_budget(
        &self,
        generation: u64,
        amount: u64,
        apply: bool,
    ) -> Result<Value, (String, Value)> {
        use crate::budgets::{grouped, unified_capacity};
        let unavailable = || ("device_unavailable".to_owned(), Value::Null);
        let f = self.fleet.as_ref().ok_or_else(unavailable)?;
        let mut plan = f.plan.lock().await;
        let mut details = json!({"generation":plan.generation,"projected_mib":{},"blockers":[]});
        if plan.generation != generation {
            return Err(("stale_version".into(), details));
        }
        if plan.gpu_host.is_some() {
            return Err(("invalid_state".into(), Value::Null));
        }
        let (min, max) = unified_capacity(plan.simulated)
            .map_err(|_| unavailable())?
            .allowed();
        if !(min..=max).contains(&amount) {
            let limit = if amount < min {
                format!("at least {}", grouped(min / MIB))
            } else {
                format!("at most {}", grouped(max / MIB))
            };
            return Err((
                "invalid_request".into(),
                json!({"message":format!("The budget of unified can be {limit} MiB.")}),
            ));
        }
        let shares = if f.workers.len() == 1 {
            vec![amount]
        } else {
            plan.shares(amount).map_err(|reason| {
                details["message"] = json!(reason);
                ("unsafe_budget".into(), details.clone())
            })?
        };
        let old = if f.workers.len() == 1 {
            vec![plan.total]
        } else {
            plan.shares(plan.total).map_err(|_| unavailable())?
        };
        let mut peak = 0u64;
        let mut versions = vec![];
        let mut blocked = vec![];
        let mut messages = vec![];
        let mut unsafe_change = false;
        for (i, w) in f.workers.iter().enumerate() {
            let v = w.local_status().await.map_err(|_| unavailable())?["generation"]
                .as_u64()
                .ok_or_else(unavailable)?;
            versions.push(v);
            let Message::Reply {
                error,
                projected,
                message,
                blockers,
                ..
            } = w
                .change_share(shares[i], v, false)
                .await
                .map_err(|_| unavailable())?
            else {
                return Err(unavailable());
            };
            if !apply && !message.is_empty() {
                messages.push(message)
            }
            peak = peak.saturating_add(projected.get("unified").copied().unwrap_or_default());
            if let Some(code) = error {
                if code != "unsafe_budget" {
                    return Err((code, details));
                }
                unsafe_change = true;
                blocked.extend(blockers);
            }
        }
        details["projected_mib"]["unified"] = json!(peak.div_ceil(MIB));
        if unsafe_change {
            details["blockers"] = json!(blocked);
            return Err(("unsafe_budget".into(), details));
        }
        if apply && amount != plan.total {
            for (i, w) in f.workers.iter().enumerate() {
                if shares[i] == old[i] {
                    continue;
                }
                let failure = match w.change_share(shares[i], versions[i], true).await {
                    Ok(Message::Reply {
                        error: None,
                        message,
                        ..
                    }) => {
                        if !message.is_empty() {
                            messages.push(message)
                        }
                        continue;
                    }
                    Ok(Message::Reply {
                        error: Some(code),
                        blockers,
                        ..
                    }) => {
                        details["blockers"] = json!(blockers);
                        code
                    }
                    _ => {
                        self.stop(0.);
                        return Err(unavailable());
                    }
                };
                for j in (0..i).rev() {
                    if shares[j] != old[j]
                        && !matches!(
                            f.workers[j]
                                .change_share(old[j], versions[j] + 1, true)
                                .await,
                            Ok(Message::Reply { error: None, .. })
                        )
                    {
                        self.stop(0.);
                        return Err(unavailable());
                    }
                }
                return Err((failure, details));
            }
            plan.total = amount;
            plan.generation += 1;
        }
        details["generation"] = json!(plan.generation);
        details["applied"] = json!(apply);
        details["message"] = json!(messages.join(" "));
        Ok(details)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn weights_preserve_minima_and_total() {
        let p = Allocation {
            weights: vec![3, 1],
            minimum: vec![1200, 1200],
            total: 8001,
            gpu_host: None,
            simulated: true,
            generation: 1,
        };
        assert!(p.shares(2399).is_err());
        for n in 2400..9000 {
            let s = p.shares(n).unwrap();
            assert_eq!(s.iter().sum::<u64>(), n);
            assert!(s[0] >= s[1] && s[1] >= 1200)
        }
    }
}
