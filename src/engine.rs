//! Token-level engine. Only the owner of Engine may touch its backend.
use crate::memory::{Kind, Shape};
use crate::policy::{self, Class, Config, Group, Pressure, Row};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

#[derive(Debug)]
pub struct Advance {
    pub id: u64,
    pub consumed: u64,
    pub tokens: Vec<u32>,
    pub finish: Option<String>,
}
pub trait Backend {
    fn insert(&mut self, group: u64, id: u64, prompt: &[u32], reply: u64) -> Result<(), String>;
    fn step(&mut self, group: u64, chunk: u64) -> Result<Vec<Advance>, String>;
    fn remove(&mut self, group: u64, id: u64) -> Result<(), String>;
    /// Bytes in use and, as a part of them, bytes of cache that rows hold.
    fn memory(&self) -> (u64, u64) {
        (0, 0)
    }
    /// Freed buffers that the library keeps. No other program can have them.
    fn reusable(&self) -> u64 {
        0
    }
    /// Highest bytes in use during the last operation.
    fn peak_seen(&self) -> u64 {
        self.memory().0
    }
    fn release_unused(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// False once the device has failed for good, so that no group can go on.
    fn is_alive(&self) -> bool {
        true
    }
    /// Give up a group, also one whose last operation failed.
    fn destroy(&mut self, group: u64, ids: &[u64]) -> Result<(), String> {
        ids.iter().try_for_each(|&id| self.remove(group, id))
    }
}

/// Whether the text of a failure says that memory ran out.
pub fn out_of_memory(problem: &str) -> bool {
    let text = problem.to_lowercase();
    [
        "memoryerror",
        "alloc",
        "out of memory",
        "insufficient memory",
    ]
    .iter()
    .any(|part| text.contains(part))
}
/// The device refused a row before it did any work, so nothing has changed there.
fn is_refusal(problem: &str) -> bool {
    let text = problem.to_lowercase();
    text.contains("capacity") || text.starts_with("invalid ")
}

#[derive(Default)]
pub struct Fake {
    rows: BTreeMap<(u64, u64), (u64, u64, u64)>,
    pub fail_next: bool,
    pub spike: u64,
    pub script: Vec<u32>,
    /// Size of a cache position. With zero, rows take no memory.
    pub bytes_per_token: u64,
    positions: BTreeMap<(u64, u64), u64>,
    pooled: u64,
}
impl Fake {
    fn live(&self) -> u64 {
        let mut groups = BTreeMap::<u64, (u64, u64)>::new();
        for (&(group, _), &positions) in &self.positions {
            let (rows, longest) = groups.entry(group).or_default();
            *rows += 1;
            *longest = (*longest).max(positions.div_ceil(256) * 256);
        }
        let positions: u64 = groups.values().map(|(rows, longest)| rows * longest).sum();
        positions * self.bytes_per_token
    }
}
impl Backend for Fake {
    fn memory(&self) -> (u64, u64) {
        let live = self.live();
        (self.spike + live, live)
    }
    fn reusable(&self) -> u64 {
        self.pooled
    }
    fn release_unused(&mut self) -> Result<(), String> {
        self.pooled = 0;
        Ok(())
    }
    fn insert(&mut self, g: u64, id: u64, p: &[u32], reply: u64) -> Result<(), String> {
        if self.rows.contains_key(&(g, id)) {
            return Err("duplicate".into());
        }
        self.rows.insert((g, id), (p.len() as u64, reply, 0));
        self.positions.insert((g, id), 0);
        Ok(())
    }
    fn remove(&mut self, g: u64, id: u64) -> Result<(), String> {
        self.rows.remove(&(g, id)).ok_or("missing row")?;
        let before = self.live();
        self.positions.remove(&(g, id));
        self.pooled += before - self.live();
        Ok(())
    }
    fn step(&mut self, g: u64, mut chunk: u64) -> Result<Vec<Advance>, String> {
        if std::mem::take(&mut self.fail_next) {
            return Err("injected failure".into());
        }
        let mut out = vec![];
        for (&(_, id), (pending, left, pos)) in self.rows.range_mut((g, 0)..=(g, u64::MAX)) {
            let mut a = Advance {
                id,
                consumed: 0,
                tokens: vec![],
                finish: None,
            };
            if *pending > 0 {
                if chunk == 0 {
                    continue;
                }
                a.consumed = chunk.min(*pending);
                *pending -= a.consumed;
                chunk -= a.consumed;
            } else if *left > 0 {
                a.tokens.push(
                    self.script
                        .get(*pos as usize)
                        .copied()
                        .unwrap_or((*pos % 256) as u32),
                );
                *left -= 1;
                *pos += 1;
                if *left == 0 {
                    a.finish = Some("length".into())
                }
            }
            *self.positions.entry((g, id)).or_default() += a.consumed + a.tokens.len() as u64;
            out.push(a);
        }
        Ok(out)
    }
}

#[derive(Debug, Serialize, PartialEq)]
pub struct Event {
    pub id: u64,
    pub kind: String,
    pub tokens: Vec<u32>,
}
/// Hold potential stop prefixes across incremental UTF-8 decoder callbacks.
#[derive(Default)]
pub struct StopFilter {
    stops: Vec<String>,
    pending: String,
    stopped: bool,
}
impl StopFilter {
    pub fn new(mut stops: Vec<String>) -> Self {
        stops.retain(|s| !s.is_empty());
        Self {
            stops,
            ..Self::default()
        }
    }
    pub fn push(&mut self, text: &str) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        self.pending.push_str(text);
        if let Some(i) = self.stops.iter().filter_map(|s| self.pending.find(s)).min() {
            self.pending.truncate(i);
            self.stopped = true;
            return (self.flush(), true);
        }
        let start = self
            .pending
            .char_indices()
            .find(|(i, _)| {
                self.stops
                    .iter()
                    .any(|s| s.starts_with(&self.pending[*i..]))
            })
            .map_or(self.pending.len(), |(i, _)| i);
        (self.pending.drain(..start).collect(), false)
    }
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

struct Job {
    expires_at: u64,
    client: String,
    prompt: Vec<u32>,
    group: Option<u64>,
    remaining: u64,
    left: u64,
}

/// First-victim delay across workers, then at most one cancellation per
/// fresh critical observation. All timestamps use the engine's monotonic clock.
#[derive(Clone, Copy)]
struct Before {
    pool: crate::memory::Pool,
    reserved: u64,
    active: u64,
}
#[derive(Default)]
struct Relief {
    order: u8,
    started: Option<u64>,
    last_victim: Option<u64>,
    /// When unused buffers were given back because pressure turned critical.
    freed: Option<u64>,
    /// The reading at which running rows first had no step that fits.
    stalled: Option<u64>,
    sample: Option<u64>,
    native: Option<u64>,
    available: Option<u8>,
    allocation_failed: bool,
}
impl Relief {
    fn reset(&mut self) {
        self.started = None;
        self.last_victim = None;
        self.freed = None;
        self.allocation_failed = false;
    }
    fn permitted(&mut self, now: u64, over_budget: bool) -> bool {
        let start = *self.started.get_or_insert(now);
        let stale = self.sample.is_none_or(|at| now.saturating_sub(at) > 2000);
        let urgent =
            self.allocation_failed || over_budget || stale || self.available.is_none_or(|a| a < 4);
        let fresh_since = |t: u64| {
            self.sample.is_some_and(|at| at > t)
                && (self.available.is_some_and(|a| a < 8) || self.native.is_none_or(|at| at > t))
        };
        // Memory was just given back, so an older reading no longer justifies a victim.
        if let Some(t) = self.last_victim.max(self.freed)
            && !self.allocation_failed
            && (now.saturating_sub(t) < 250 || (!fresh_since(t) && now.saturating_sub(t) < 2000))
        {
            return false;
        }
        if self.last_victim.is_none()
            && self.order > 0
            && !urgent
            && (now.saturating_sub(start) < u64::from(self.order) * 500 || !fresh_since(start))
        {
            return false;
        }
        self.last_victim = Some(now);
        self.allocation_failed = false;
        true
    }
}

pub struct Engine<B> {
    backend: B,
    pub pressure: Pressure,
    pub context: u64,
    pub fifo: bool,
    cfg: Config,
    waiting: Vec<Row>,
    groups: Vec<Group>,
    cursor: usize,
    turn: u64,
    overhead: u64,
    allocation_failed: bool,
    jobs: HashMap<u64, Job>,
    notifications: Vec<Event>,
    admissions: u64,
    ledger: crate::memory::Ledger,
    reservations: HashMap<u64, crate::memory::Reservation>,
    reasons: BTreeMap<u64, policy::Reason>,
    relief: Relief,
    closed: bool,
}
impl<B: Backend> Engine<B> {
    pub fn new(backend: B, cfg: Config) -> Self {
        Self {
            overhead: 0,
            allocation_failed: false,
            backend,
            cfg,
            pressure: Pressure::Normal,
            context: 32768,
            fifo: false,
            waiting: vec![],
            groups: vec![],
            cursor: 0,
            turn: 0,
            jobs: HashMap::new(),
            notifications: vec![],
            admissions: 0,
            ledger: Default::default(),
            reservations: Default::default(),
            reasons: Default::default(),
            relief: Relief::default(),
            closed: false,
        }
    }
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }
    pub fn reason(&self, id: u64) -> Option<policy::Reason> {
        self.reasons.get(&id).copied()
    }
    pub fn client(&self, id: u64) -> Option<&str> {
        self.jobs.get(&id).map(|j| j.client.as_str())
    }
    pub fn paused(&self, g: u64) -> bool {
        self.groups.iter().any(|x| x.id == g && x.paused)
    }
    pub fn layout(&self) -> crate::memory::Layout {
        self.cfg.layout()
    }
    pub fn budget(&self) -> u64 {
        self.cfg.budget
    }
    pub fn set_victim_order(&mut self, order: u8) -> bool {
        if order > 4 {
            return false;
        }
        self.relief.order = order;
        true
    }
    /// Record only newly measured readings, after updating pressure.
    pub fn pressure_sample(&mut self, at: u64, available: Option<u8>, allocation_failed: bool) {
        self.relief.sample = Some(at);
        self.relief.available = available;
        self.relief.native = None;
        if allocation_failed {
            self.pressure = Pressure::Critical;
        }
        if self.pressure != Pressure::Critical {
            self.relief.reset();
        }
        self.relief.allocation_failed |= allocation_failed;
    }
    /// Unused buffers were given back. The next reading shows whether that was enough.
    pub fn relieved(&mut self, now: u64) {
        self.relief.freed = Some(now)
    }
    /// Running rows wait but no step fits. If the next reading finds the same, treat it as a
    /// failed allocation, so that a victim makes room. Otherwise they would wait forever.
    fn check_stall(&mut self, stuck: bool) {
        let sample = self.relief.sample;
        if !stuck {
            self.relief.stalled = None;
        } else if self.relief.stalled.is_none() {
            self.relief.stalled = sample;
        } else if sample > self.relief.stalled {
            self.relief.stalled = None;
            self.relief.allocation_failed = true;
            self.allocation_failed = true;
            self.pressure = Pressure::Critical;
        }
    }
    pub fn native_signal(&mut self, at: u64) {
        self.relief.native = Some(at)
    }
    /// Memory ran out since the last call. The next reading then counts as critical.
    pub fn take_allocation_failure(&mut self) -> bool {
        std::mem::take(&mut self.allocation_failed)
    }
    /// An allocation failed, so memory should be read again at once.
    pub fn needs_reading(&self) -> bool {
        self.allocation_failed
    }
    /// The device has failed for good.
    pub fn is_closed(&self) -> bool {
        self.closed
    }
    /// What the processes of this worker hold beside the memory that the library counts.
    pub fn note_footprint(&mut self, bytes: u64) {
        let (used, _) = self.backend.memory();
        self.overhead = bytes.saturating_sub(used + self.backend.reusable());
    }
    pub fn set_baseline(&mut self) {
        self.cfg.baseline = self.memory().0;
    }
    pub fn baseline(&self) -> u64 {
        self.cfg.baseline
    }
    pub fn within_budget(&self) -> bool {
        self.memory().0 <= self.cfg.budget
    }
    pub fn preview(&self, bytes: u64) -> policy::Preview {
        let (used, live) = self.memory();
        policy::preview(&self.cfg, &self.groups, used, live, bytes)
    }
    pub fn projected_peak(&self) -> Option<u64> {
        self.preview(self.budget()).projected_peak
    }
    pub fn preview_budget(&self, bytes: u64) -> bool {
        self.preview(bytes).safe
    }
    pub(crate) fn impossible_waiters(&self, bytes: u64) -> Vec<u64> {
        if bytes >= self.budget() || self.waiting.is_empty() {
            return vec![];
        }
        let mut cfg = self.cfg.clone();
        cfg.budget = bytes;
        self.waiting
            .iter()
            .filter(|r| policy::check_alone(&cfg, r).is_some())
            .map(|r| r.id)
            .collect()
    }
    pub fn apply_budget(&mut self, bytes: u64) -> bool {
        if !self.preview_budget(bytes) {
            return false;
        }
        for id in self.impossible_waiters(bytes) {
            self.finish(id, "reject_budget");
        }
        self.cfg.budget = bytes;
        true
    }
    pub fn stop(&mut self, id: u64) {
        self.finish(id, "stop")
    }
    pub fn set_class(&mut self, id: u64, class: Class) -> bool {
        let Some(row) = self.waiting.iter().find(|r| r.id == id) else {
            return false;
        };
        self.set_class_at(id, class, row.arrival_ms)
    }
    /// Class changes preserve FIFO age and may only extend a live deadline.
    pub fn set_class_at(&mut self, id: u64, class: Class, now: u64) -> bool {
        let Some(row) = self.waiting.iter_mut().find(|r| r.id == id) else {
            return false;
        };
        let job = self.jobs.get_mut(&id).expect("queued job");
        if now >= job.expires_at {
            return false;
        }
        if row.class != class {
            row.class = class;
            job.expires_at = job.expires_at.max(self.cfg.deadline(class, now));
        }
        true
    }
    pub fn pause_group(&mut self, group: u64, paused: bool) -> bool {
        let found = self.groups.iter_mut().find(|g| g.id == group);
        found.map(|g| g.paused = paused).is_some()
    }
    pub fn reserved_positions(&self) -> u64 {
        self.ledger.reserved(crate::memory::Layout {
            block: self.cfg.block,
            cells: self.cfg.cells.is_some(),
        })
    }
    pub fn is_idle(&self) -> bool {
        self.jobs.is_empty()
    }
    pub fn groups(&self) -> &[Group] {
        &self.groups
    }
    pub fn waiting(&self) -> &[Row] {
        &self.waiting
    }
    /// Everything this worker holds, with reusable buffers and the rest of its processes.
    /// More cache than was reserved means that some of it is not accounted for. Then none counts.
    pub fn memory(&self) -> (u64, u64) {
        let (used, live) = self.backend.memory();
        let reserved = self
            .reserved_positions()
            .saturating_mul(self.cfg.bytes_per_token);
        let used = used
            .saturating_add(self.backend.reusable())
            .saturating_add(self.overhead);
        (used, if live <= reserved { live } else { 0 })
    }
    fn chunk(&self) -> u64 {
        if self.pressure.level() == Pressure::Normal {
            self.cfg.chunk
        } else {
            self.cfg.constrained_chunk
        }
    }
    /// Measured before an operation, to compare its price with what it really took.
    fn before(&self) -> Before {
        let (used, live) = self.memory();
        let reserved = self.reserved_positions();
        Before {
            pool: crate::memory::Pool {
                baseline: self.cfg.baseline,
                used,
                live,
                budget: self.cfg.budget,
            },
            reserved: self.cfg.cells.map_or(reserved, |_| 0) * self.cfg.bytes_per_token,
            active: self.backend.memory().0,
        }
    }
    fn learn(&mut self, kind: Kind, rows: usize, positions: u64, chunk: u64, before: Before) {
        let (after, peak) = (self.backend.memory().0, self.backend.peak_seen());
        if let Some(table) = self.cfg.calibration.as_mut().filter(|_| !self.fifo) {
            let shape = Shape {
                kind,
                rows,
                chunk,
                positions,
            };
            let base = before.pool.base(before.reserved);
            table.learn(shape, base, before.active.max(after), peak);
        }
    }
    fn emit(&mut self, id: u64, kind: &str) {
        self.notifications.push(Event {
            id,
            kind: kind.into(),
            tokens: vec![],
        })
    }
    pub fn submit(
        &mut self,
        id: u64,
        client: &str,
        class: Class,
        prompt: Vec<u32>,
        reply: u64,
        now_ms: u64,
    ) -> Result<(), String> {
        if self.jobs.contains_key(&id) {
            return Err("duplicate".into());
        }
        let n = prompt.len() as u64;
        let reason = if self.closed {
            Some("failed_device")
        } else if self.pressure == Pressure::Critical {
            Some("reject_pressure")
        } else if n == 0 || reply == 0 || n.saturating_add(reply) > self.context {
            Some("reject_context")
        } else if self.waiting.len() >= self.cfg.max_waiting
            || self
                .waiting
                .iter()
                .filter(|r| self.jobs[&r.id].client == client)
                .count()
                >= self.cfg.max_per_client
            || self
                .waiting
                .iter()
                .map(|r| r.prompt)
                .sum::<u64>()
                .saturating_add(n)
                > self.cfg.max_waiting_tokens
        {
            Some("reject_queue_full")
        } else {
            None
        };
        if let Some(reason) = reason {
            self.emit(id, reason);
            return Err(reason.into());
        }
        self.jobs.insert(
            id,
            Job {
                expires_at: self.cfg.deadline(class, now_ms),
                client: client.into(),
                prompt,
                group: None,
                remaining: n,
                left: reply,
            },
        );
        self.waiting.push(Row {
            id,
            class,
            prompt: n,
            reply,
            arrival_ms: now_ms,
            bypasses: 0,
            admitted: 0,
            prompt_done: 0,
        });
        self.emit(id, "queued");
        Ok(())
    }
    pub fn cancel(&mut self, id: u64) {
        self.finish(id, "canceled_client")
    }
    pub fn cancel_with_reason(&mut self, id: u64, reason: &str) {
        match reason {
            "canceled_operator"
            | "canceled_shutdown"
            | "canceled_slow_consumer"
            | "canceled_pressure" => self.finish(id, reason),
            _ => self.cancel(id),
        }
    }
    fn finish(&mut self, id: u64, kind: &str) {
        self.end(id, kind, false)
    }
    /// A failure that cost one group. The other groups go on, unless the device is gone.
    fn lose(&mut self, g: u64, others: &[u64], problem: &str) {
        eprintln!("group {g} was lost");
        let rows = match self.groups.iter().position(|x| x.id == g) {
            Some(i) => self.groups.remove(i).rows,
            None => vec![],
        };
        let ids: Vec<_> = rows.iter().map(|r| r.id).collect();
        let held: Vec<_> = ids.iter().chain(others).copied().collect();
        let _ = self.backend.destroy(g, &held);
        let _ = self.backend.release_unused();
        for id in ids {
            self.jobs.remove(&id);
            if let Some(reservation) = self.reservations.remove(&id) {
                self.ledger.begin_release(&reservation);
                self.ledger.finish_release(&reservation);
            }
            self.emit(id, "failed_device");
        }
        if !self.backend.is_alive() {
            self.fail();
        } else if out_of_memory(problem) {
            self.allocation_failed = true;
            self.pressure = Pressure::Critical;
            self.relief.freed = self.relief.sample;
        }
    }
    /// `by_itself` is true for a row that the device has ended, and not the engine.
    fn end(&mut self, id: u64, kind: &str, by_itself: bool) {
        let Some(job) = self.jobs.remove(&id) else {
            return;
        };
        if let Some(g) = job.group {
            let before = self.before();
            let reservation = self.reservations.remove(&id).expect("missing reservation");
            self.ledger.begin_release(&reservation);
            if let Err(problem) = self.backend.remove(g, id) {
                self.ledger.finish_release(&reservation);
                let group = self.groups.iter_mut().find(|x| x.id == g);
                group.unwrap().rows.retain(|r| r.id != id);
                self.emit(id, kind);
                self.lose(g, &[id], &problem);
                return;
            }
            self.ledger.finish_release(&reservation);
            let left = self.groups.iter().find(|x| x.id == g).unwrap();
            let left = left.rows.iter().filter(|r| r.id != id);
            let (rows, longest) =
                left.fold((0, 0), |(n, most), r| (n + 1, most.max(r.positions())));
            if !by_itself && rows > 0 {
                self.learn(Kind::Remove, rows, longest, self.chunk(), before);
            }
            self.groups.retain_mut(|group| {
                group.rows.retain(|r| r.id != id);
                !group.rows.is_empty()
            });
        } else {
            self.waiting.retain(|r| r.id != id)
        }
        self.emit(id, kind)
    }
    fn fail(&mut self) {
        self.closed = true;
        let mut ids: Vec<_> = self.jobs.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            if let Some(g) = self.jobs[&id].group {
                let reservation = self.reservations.remove(&id).expect("missing reservation");
                self.ledger.begin_release(&reservation);
                if self.backend.remove(g, id).is_ok() {
                    self.ledger.finish_release(&reservation);
                }
            }
            self.emit(id, "failed_device");
        }
        self.jobs.clear();
        self.waiting.clear();
        self.groups.clear()
    }
    fn admit(&mut self, id: u64, g: u64) {
        let Some(i) = self.waiting.iter().position(|r| r.id == id) else {
            return;
        };
        let mut row = self.waiting.remove(i);
        self.admissions += 1;
        row.admitted = self.admissions;
        let before = self.before();
        let job = self.jobs.get_mut(&id).unwrap();
        let reservation = self
            .ledger
            .reserve(g, id, row.positions())
            .expect("duplicate reservation");
        self.reservations.insert(id, reservation);
        let inserted = self.backend.insert(g, id, &job.prompt, row.reply);
        if let Err(problem) = &inserted
            && self.backend.is_alive()
            && is_refusal(problem)
        {
            let reservation = self.reservations.remove(&id).unwrap();
            self.ledger.begin_release(&reservation);
            self.ledger.finish_release(&reservation);
            self.jobs.remove(&id);
            self.emit(id, "failed_device");
            return;
        }
        job.group = Some(g);
        if let Some(group) = self.groups.iter_mut().find(|x| x.id == g) {
            group.rows.push(row)
        } else {
            self.groups.push(Group {
                id: g,
                rows: vec![row],
                last_step: 0,
                paused: false,
            })
        }
        if let Err(problem) = inserted {
            self.lose(g, &[], &problem);
            return;
        }
        let rows = &self.groups.iter().find(|x| x.id == g).unwrap().rows;
        if rows.len() > 1 {
            let longest = rows.iter().map(Row::positions).max().unwrap_or(0);
            let rows = rows.len();
            self.learn(Kind::Join, rows, longest, self.chunk(), before);
        }
        self.emit(id, "admitted")
    }
    pub fn tick(&mut self, now_ms: u64) -> Vec<Event> {
        if self.pressure != Pressure::Critical || self.is_idle() {
            self.relief.reset();
        }
        if !self.within_budget() && self.backend.reusable() > 0 {
            let _ = self.backend.release_unused();
        }
        if !self.is_idle() {
            self.dispatch(now_ms)
        }
        std::mem::take(&mut self.notifications)
    }
    fn dispatch(&mut self, now: u64) {
        let (used, live) = self.memory();
        let mut d = self.plan(used, live, now);
        // Reusable buffers count as in use. Give them back if that lets more work run, or a
        // request could wait forever for memory that only this engine can free.
        let spare = self.backend.reusable();
        let gain = |d: &policy::Decision| (d.admit.len(), d.next.map_or(0, |_| d.chunk));
        let short = d.reasons.values().any(|reason| {
            use policy::Reason::*;
            matches!(reason, WaitMemory | WaitInteractiveReserve)
        });
        let slow = gain(&d).1 < self.chunk() && !self.groups.is_empty();
        if spare > 0 && !self.fifo && (short || slow) {
            let second = self.plan(used.saturating_sub(spare), live, now);
            if gain(&second).0 > gain(&d).0 || gain(&second).1 > gain(&d).1 {
                let _ = self.backend.release_unused();
                let (now_used, now_live) = self.memory();
                d = if (now_used, now_live) == (used.saturating_sub(spare), live) {
                    second
                } else {
                    self.plan(now_used, now_live, now)
                };
            }
        }
        self.reasons = d.reasons;
        for id in d.expires {
            self.finish(id, "expired")
        }
        for id in d.rejected {
            self.finish(id, "reject_budget")
        }
        if let Some(id) = d.victim {
            if self.relief.permitted(now, used > self.budget()) {
                self.finish(id, "canceled_pressure");
            } else {
                self.reasons.remove(&id);
            }
            return;
        }
        if matches!(self.pressure, Pressure::Critical | Pressure::Unknown) {
            return;
        }
        let next = if self.fifo {
            self.fill_fifo();
            self.groups.iter().find(|g| !g.paused).map(|g| g.id)
        } else {
            for (id, n) in d.bypasses {
                if let Some(row) = self.waiting.iter_mut().find(|r| r.id == id) {
                    row.bypasses = n
                }
            }
            for (id, g) in d.admit {
                self.admit(id, g);
                if self.allocation_failed || self.closed {
                    return;
                }
            }
            self.cursor = d.cursor;
            d.next
        };
        self.check_stall(next.is_none() && self.groups.iter().any(|g| !g.paused));
        let Some(g) = next else { return };
        let Some(group) = self.groups.iter_mut().find(|x| x.id == g) else {
            return;
        };
        self.turn += 1;
        group.last_step = self.turn;
        let kind = if group.rows.iter().any(|r| r.prompt_done < r.prompt) {
            Kind::Prefill
        } else {
            Kind::Decode
        };
        let rows = group.rows.len();
        let longest = group.rows.iter().map(Row::positions).max().unwrap_or(0);
        let (before, chunk) = (self.before(), d.chunk.max(1));
        let out = self.backend.step(g, chunk);
        // Also learn from a failure, or the same plan would fail again.
        if out.as_ref().err().is_none_or(|e| out_of_memory(e)) {
            self.learn(kind, rows, longest, chunk, before);
        }
        let out = match out {
            Ok(out) => out,
            Err(problem) => {
                self.lose(g, &[], &problem);
                return;
            }
        };
        for a in out {
            let id = a.id;
            if self.groups.iter().all(|x| x.id != g) {
                return; // The group was lost while a row of it ended.
            }
            let Some(job) = self.jobs.get_mut(&id) else {
                self.fail();
                return;
            };
            let n = a.tokens.len() as u64;
            if job.group != Some(g) || job.remaining < a.consumed || job.left < n {
                self.fail();
                return;
            }
            job.remaining -= a.consumed;
            let group = self.groups.iter_mut().find(|x| x.id == g);
            if let Some(row) = group.and_then(|x| x.rows.iter_mut().find(|r| r.id == id)) {
                row.prompt_done += a.consumed
            }
            job.left -= n;
            let complete = job.left == 0;
            if a.consumed > 0 {
                self.emit(id, "chunk")
            }
            if n > 0 {
                self.notifications.push(Event {
                    id,
                    kind: "delta".into(),
                    tokens: a.tokens,
                })
            }
            if let Some(kind) = a.finish {
                self.end(id, &kind, true)
            } else if complete {
                self.finish(id, "length")
            }
        }
    }
    fn plan(&self, used: u64, live: u64, now: u64) -> policy::Decision {
        policy::decide_with_deadline(
            &self.cfg,
            &self.groups,
            &self.waiting,
            self.cursor,
            self.pressure,
            used,
            live,
            now,
            |row| self.jobs[&row.id].expires_at,
        )
    }
    fn fill_fifo(&mut self) {
        if self.paused(1) {
            return;
        }
        while let Some(row) = self.waiting.first() {
            if !(self.pressure == Pressure::Normal || self.pressure.is_trial())
                || self.jobs.len() - self.waiting.len() >= self.cfg.max_active
            {
                break;
            }
            let mut groups = self.groups.clone();
            if groups.is_empty() {
                groups.push(Group {
                    id: 1,
                    last_step: 0,
                    paused: false,
                    rows: vec![],
                })
            }
            groups[0].rows.push(row.clone());
            let (used, live) = self.memory();
            if !policy::fits(&self.cfg, &groups, used, live) {
                let _ = self.backend.release_unused();
                let (used, live) = self.memory();
                if !policy::fits(&self.cfg, &groups, used, live) {
                    break;
                }
            }
            self.admit(row.id, 1);
            if self.pressure.is_trial() {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lowering_budget_ends_only_impossible_waiters() {
        let mut e = Engine::new(Fake::default(), Config::default());
        e.pressure = Pressure::Constrained;
        e.submit(1, "a", Class::Normal, vec![1], 24000, 0).unwrap();
        e.submit(2, "a", Class::Normal, vec![1], 8, 0).unwrap();
        let reduced = 2700 * crate::memory::MIB;
        assert_eq!(e.impossible_waiters(reduced), [1]);
        assert_eq!(e.waiting().len(), 2);
        assert!(e.apply_budget(reduced));
        assert_eq!(e.waiting()[0].id, 2);
        assert!(
            e.tick(2)
                .iter()
                .any(|ev| ev.id == 1 && ev.kind == "reject_budget")
        );
    }
    #[test]
    fn reclassification_keeps_arrival_and_later_expiry() {
        let mut e = Engine::new(
            Fake::default(),
            Config {
                timeout_ms: [10, 30, 60],
                ..Default::default()
            },
        );
        e.pressure = Pressure::Constrained;
        e.submit(1, "a", Class::Normal, vec![1], 1, 0).unwrap();
        e.submit(2, "a", Class::Interactive, vec![1], 1, 6).unwrap();
        assert!(e.set_class_at(1, Class::Interactive, 8));
        assert_eq!(e.waiting()[0].arrival_ms, 0);
        assert!(e.set_class_at(2, Class::Normal, 14));
        assert!(e.set_class_at(1, Class::Interactive, 29));
        assert!(!e.set_class_at(1, Class::Background, 30));
        assert!(e.tick(30).iter().any(|m| m.id == 1 && m.kind == "expired"));
        assert_eq!(e.waiting()[0].id, 2);
        assert!(!e.tick(43).iter().any(|m| m.kind == "expired"));
        assert!(e.tick(44).iter().any(|m| m.id == 2 && m.kind == "expired"));
    }
    #[test]
    fn a_failed_group_costs_no_other_group() {
        let mut e = Engine::new(Fake::default(), Config::default());
        e.submit(1, "a", Class::Interactive, vec![0; 512], 400, 0)
            .unwrap();
        e.submit(2, "b", Class::Background, vec![0; 6000], 400, 0)
            .unwrap();
        let mut now = 0;
        while e.groups().len() < 2 {
            e.tick(now);
            now += 1;
            assert!(now < 100);
        }
        e.backend_mut().fail_next = true;
        let events = e.tick(now);
        let lost = events.iter().filter(|x| x.kind == "failed_device").count();
        assert_eq!((lost, e.groups().len(), e.is_closed()), (1, 1, false));
        let left = e.groups()[0].rows[0].id;
        let done = (now + 1..now + 900)
            .flat_map(|t| e.tick(t))
            .any(|x| x.id == left && x.kind == "length");
        assert!(done && e.is_idle());
    }
    #[test]
    fn failure_terminates_every_job_once() {
        let mut e = Engine::new(
            Fake {
                fail_next: true,
                ..Default::default()
            },
            Config::default(),
        );
        for i in 1..4 {
            e.submit(i, "client", Class::Normal, vec![0; 512], 32, 0)
                .unwrap()
        }
        let events: Vec<_> = (0..4).flat_map(|now| e.tick(now)).collect();
        assert_eq!(
            events.iter().filter(|x| x.kind == "failed_device").count(),
            3
        );
        assert!(e.is_idle());
    }
    #[test]
    fn cancel_middle() {
        let mut e = Engine::new(
            Fake {
                script: vec![9, 8],
                ..Default::default()
            },
            Config::default(),
        );
        for i in 1..4 {
            e.submit(i, "client", Class::Normal, vec![0; 512], 2, 0)
                .unwrap()
        }
        e.tick(0);
        e.cancel(2);
        e.cancel(2);
        let events: Vec<_> = (1..100).flat_map(|now| e.tick(now)).collect();
        assert_eq!(
            events
                .iter()
                .filter(|x| x.kind == "canceled_client")
                .count(),
            1
        );
        for id in [1, 3] {
            assert_eq!(
                events
                    .iter()
                    .filter(|x| x.id == id)
                    .flat_map(|x| x.tokens.clone())
                    .collect::<Vec<_>>(),
                [9, 8]
            )
        }
        assert!(e.is_idle())
    }
}

#[cfg(test)]
mod controls {
    use super::*;
    #[test]
    fn pause_budget_and_release() {
        let mut e = Engine::new(Fake::default(), Config::default());
        e.submit(42, "client", Class::Normal, vec![1; 512], 32, 0)
            .unwrap();
        assert!(e.set_class(42, Class::Interactive));
        e.tick(0);
        let group = e.groups()[0].id;
        assert!(e.pause_group(group, true));
        assert!(e.tick(1).is_empty());
        assert!(!e.apply_budget(1));
        assert!(e.apply_budget(e.budget()));
        assert!(e.reserved_positions() > 0);
        assert!(e.pause_group(group, false));
        assert!(!e.tick(2).is_empty());
        e.stop(42);
        assert_eq!(e.reserved_positions(), 0);
    }
    #[test]
    fn stop_without_prefix_leak() {
        let mut s = StopFilter::new(vec!["🐈end".into()]);
        assert_eq!(s.push("hello🐈e"), ("hello".into(), false));
        assert_eq!(s.push("nd!"), ("".into(), true));
        assert_eq!(s.flush(), "");
    }
}

#[cfg(test)]
mod relief_tests {
    use super::*;
    fn critical(order: u8) -> Engine<Fake> {
        let mut e = Engine::new(Fake::default(), Config::default());
        for i in 1..=3 {
            e.submit(i, "c", Class::Normal, vec![1; 512], 32, 0)
                .unwrap();
        }
        e.tick(0);
        assert!(e.set_victim_order(order));
        e.pressure = Pressure::Critical;
        e.pressure_sample(1, Some(6), false);
        e
    }
    fn victims(e: &mut Engine<Fake>, ms: u64) -> usize {
        e.tick(ms)
            .iter()
            .filter(|event| event.kind == "canceled_pressure")
            .count()
    }
    #[test]
    fn stagger_and_require_another_reading() {
        for order in 0..=4 {
            let mut e = critical(order);
            assert!(!e.set_victim_order(5));
            let deadline = 1 + 500 * u64::from(order);
            if order != 0 {
                assert_eq!(victims(&mut e, 1), 0);
                assert_eq!(victims(&mut e, deadline - 1), 0);
                assert_eq!(victims(&mut e, deadline), 0);
                e.pressure_sample(deadline, Some(7), false);
            }
            assert_eq!(victims(&mut e, deadline), 1);
            assert_eq!(victims(&mut e, deadline + 500), 0);
            e.pressure_sample(deadline + 501, Some(7), false);
            assert_eq!(victims(&mut e, deadline + 501), 1);
        }
    }
    #[test]
    fn stale_native_signal_does_not_trigger_cancel() {
        let mut e = critical(1);
        e.pressure_sample(1, Some(25), false);
        e.native_signal(1);
        assert_eq!(victims(&mut e, 1), 0);
        e.pressure_sample(501, Some(24), false);
        e.native_signal(1);
        assert_eq!(victims(&mut e, 501), 0);
        e.native_signal(501);
        assert_eq!(victims(&mut e, 501), 1);
    }
    #[test]
    fn freed_buffers_get_a_reading_before_a_victim() {
        let mut e = critical(0);
        e.relieved(1);
        assert_eq!(victims(&mut e, 1), 0);
        assert_eq!(victims(&mut e, 400), 0);
        e.pressure_sample(501, Some(7), false);
        assert_eq!(victims(&mut e, 501), 1);
    }
    #[test]
    fn rows_that_can_never_step_again_lose_a_victim() {
        let mut e = critical(0);
        e.pressure = Pressure::Constrained;
        e.pressure_sample(1, Some(50), false);
        e.backend_mut().spike = u64::MAX;
        assert_eq!(victims(&mut e, 2), 0);
        assert_eq!(victims(&mut e, 3), 0);
        e.pressure_sample(501, Some(50), false);
        assert_eq!(victims(&mut e, 501), 0);
        assert_eq!(victims(&mut e, 502), 1);
    }
    #[test]
    fn emergencies_skip_delay() {
        for available in [None, Some(3)] {
            let mut e = critical(4);
            assert_eq!(victims(&mut e, 1), 0);
            e.pressure_sample(2, available, false);
            assert_eq!(victims(&mut e, 2), 1);
        }
        let mut e = critical(4);
        e.pressure_sample(1, Some(15), true);
        assert_eq!(victims(&mut e, 1), 1);
        let mut e = critical(4);
        e.backend_mut().spike = u64::MAX;
        assert_eq!(victims(&mut e, 1), 1);
        let mut e = critical(4);
        assert_eq!(victims(&mut e, 2002), 1);
    }
    #[test]
    fn recovery_cancels_wait() {
        let mut e = critical(2);
        assert_eq!(victims(&mut e, 1), 0);
        e.pressure = Pressure::Constrained;
        assert_eq!(victims(&mut e, 20), 0);
        e.pressure = Pressure::Critical;
        e.pressure_sample(1200, Some(5), false);
        assert_eq!(victims(&mut e, 1200), 0);
    }
    #[test]
    fn preview_is_non_mutating_and_cancel_preserves_operator_reason() {
        let mut e = critical(1);
        let before = e.budget();
        let preview = e.preview(1);
        assert!(!preview.safe);
        assert_eq!(preview.blockers, [1, 2, 3]);
        assert!(preview.projected_peak.unwrap() > 1);
        assert!(e.projected_peak().unwrap() <= before);
        assert_eq!(e.budget(), before);
        e.cancel_with_reason(1, "canceled_operator");
        e.cancel_with_reason(2, "canceled_shutdown");
        let events = e.tick(1);
        assert_eq!(events[0].kind, "canceled_operator");
        assert_eq!(events[1].kind, "canceled_shutdown");
    }
}
