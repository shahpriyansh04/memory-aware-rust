//! Pure scheduling for a single model and cache layout per worker.
use crate::memory::{Calibration, Kind, Layout, MIB, Pool, Shape};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Class {
    Interactive,
    Normal,
    Background,
}
use Class::{Background as B, Interactive as I, Normal as N};
const CYCLE: [Class; 7] = [I, N, I, B, I, N, I];
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Pressure {
    #[default]
    Normal,
    Constrained,
    Critical,
    Unknown,
    /// Memory has recovered. One request may start before all others.
    Trial,
    /// One request may start because the wait was long, though memory has not fully recovered.
    #[serde(rename = "constrained_trial")]
    ConstrainedTrial,
}
impl Pressure {
    pub fn is_trial(self) -> bool {
        matches!(self, Self::Trial | Self::ConstrainedTrial)
    }
    /// What the service reports. A trial is a rule for admissions, not a level.
    pub fn level(self) -> Self {
        match self {
            Self::Trial => Self::Normal,
            Self::ConstrainedTrial => Self::Constrained,
            level => level,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Row {
    pub id: u64,
    pub class: Class,
    pub prompt: u64,
    pub reply: u64,
    pub arrival_ms: u64,
    pub bypasses: u64,
    /// Position in the order of admission. Zero while the request waits.
    #[serde(default)]
    pub admitted: u64,
    /// Prompt tokens the model has read. A group with an unread prompt is still prefilling.
    #[serde(default)]
    pub prompt_done: u64,
}
impl Row {
    fn age(&self) -> (u64, u64) {
        (self.arrival_ms, self.id)
    }
    pub fn positions(&self) -> u64 {
        self.prompt.saturating_add(self.reply)
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Group {
    pub id: u64,
    pub rows: Vec<Row>,
    pub last_step: u64,
    /// Keeps its reservation, but takes no new rows and no turns.
    #[serde(default)]
    pub paused: bool,
}
impl Group {
    fn class(&self) -> Class {
        self.rows[0].class
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub max_active: usize,
    pub max_padding_percent: u64,
    pub comfort_percent: u64,
    pub protect_after_bypasses: u64,
    pub timeout_ms: [u64; 3],
    pub max_groups: usize,
    pub budget: u64,
    pub baseline: u64,
    pub temporary: u64,
    pub bytes_per_token: u64,
    pub max_waiting: usize,
    pub max_per_client: usize,
    pub max_waiting_tokens: u64,
    pub chunk: u64,
    pub constrained_chunk: u64,
    pub block: u64,
    pub cells: Option<u64>,
    pub reserve_tokens: u64,
    pub calibration: Option<Calibration>,
    /// Additional dense pools with their per-position byte costs.
    pub extra_pools: Vec<(Pool, u64)>,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            max_active: 8,
            max_padding_percent: 25,
            comfort_percent: 85,
            protect_after_bypasses: 8,
            timeout_ms: [30000, 120000, 1800000],
            max_groups: 3,
            budget: 8192 * MIB,
            baseline: 1792 * MIB,
            temporary: 384 * MIB,
            bytes_per_token: 28672,
            max_waiting: 32,
            max_per_client: 8,
            max_waiting_tokens: 131072,
            chunk: 256,
            constrained_chunk: 64,
            block: 256,
            cells: None,
            reserve_tokens: 2560,
            calibration: None,
            extra_pools: vec![],
        }
    }
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Decision {
    /// Reason for every waiting request and any active victim, keyed by ID.
    #[serde(default)]
    pub reasons: std::collections::BTreeMap<u64, Reason>,
    #[serde(default)]
    pub required: std::collections::BTreeMap<u64, Requirement>,
    pub admit: Vec<(u64, u64)>,
    pub next: Option<u64>,
    pub victim: Option<u64>,
    pub cursor: usize,
    pub exclusive: Vec<u64>,
    pub bypasses: Vec<(u64, u64)>,
    pub expires: Vec<u64>,
    pub rejected: Vec<u64>,
    pub chunk: u64,
    pub minimum_budget: Vec<(u64, u64)>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    AdmittedJoin,
    AdmittedNewGroup,
    WaitMemory,
    WaitInteractiveReserve,
    WaitGroupSlot,
    WaitRowSlot,
    WaitPadding,
    WaitPressure,
    WaitProtectedRequest,
    WaitExclusive,
    RejectBudget,
    Expired,
    CanceledPressure,
}

/// Captures every input to a scheduling decision, including calibration.
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct Snapshot {
    pub config: Config,
    pub generation: u64,
    pub groups: Vec<Group>,
    pub waiting: Vec<Row>,
    pub cursor: usize,
    pub pressure: Pressure,
    pub used: u64,
    pub live: u64,
    pub now_ms: u64,
}
impl Snapshot {
    pub fn replay(&self) -> Decision {
        decide(
            &self.config,
            &self.groups,
            &self.waiting,
            self.cursor,
            self.pressure,
            self.used,
            self.live,
            self.now_ms,
        )
    }
    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string(self)
    }
    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        serde_json::from_str(json)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Requirement {
    Uncalibrated,
    Budget {
        primary: u64,
        cells: Option<u64>,
        extra: Vec<u64>,
    },
}

/// Returns None when the row can start alone. Extra budgets are in Config order.
pub fn check_alone(cfg: &Config, row: &Row) -> Option<Requirement> {
    idle_cost(&Prices::new(cfg), row).err()
}

/// Return both costs so the same calibrated price can be used for the reserve check.
fn idle_cost(prices: &Prices, row: &Row) -> Result<(u64, u64), Requirement> {
    let cfg = prices.cfg;
    let view = View::new(prices, cfg.baseline, 0).idle();
    let k = cfg.layout().price([row.positions()]).positions;
    let Some(temp) = prices.temporary(Steps::New, 1, row.positions(), cfg.chunk) else {
        return Err(Requirement::Uncalibrated);
    };
    if view.score(k, temp).is_some() {
        return Ok((k, temp));
    }
    Err(Requirement::Budget {
        primary: view.pool.minimum(cfg.dense(k), temp),
        cells: cfg.cells.map(|_| k),
        extra: cfg
            .extra_pools
            .iter()
            .map(|(pool, bpt)| pool.minimum(k.saturating_mul(*bpt), 0))
            .collect(),
    })
}

#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct Recovery {
    level: Pressure,
    since: u64,
    healthy: u8,
    last: Option<u64>,
}
impl Recovery {
    pub fn update(
        &mut self,
        now: u64,
        available: Option<u8>,
        stale: bool,
        within: bool,
        native: Pressure,
        trial_admitted: bool,
    ) -> Pressure {
        use Pressure::*;
        let raw = match available {
            _ if native == Critical => Critical,
            None => Unknown,
            _ if stale => Constrained,
            Some(a) if a < 8 => Critical,
            Some(a) if a < 15 || !within || native != Normal => Constrained,
            _ => Normal,
        };
        if raw != Normal {
            *self = Self {
                level: raw,
                since: now,
                ..Default::default()
            };
        } else if self.level.is_trial() && trial_admitted {
            self.level = Normal
        } else if !matches!(self.level, Normal | Trial) {
            if matches!(self.level, Critical | Unknown) {
                self.since = now;
            }
            if self.level != ConstrainedTrial {
                self.level = Constrained;
            }
            if available.unwrap_or_default() < 20 {
                self.healthy = 0;
                self.last = None
            } else if self.last.is_none_or(|t| now.saturating_sub(t) >= 250) {
                self.healthy += 1;
                self.last = Some(now)
            }
            if self.healthy >= 5 {
                self.level = Trial
            } else if now.saturating_sub(self.since) >= 60000 {
                self.level = ConstrainedTrial
            }
        }
        self.level
    }
}
impl Config {
    pub fn layout(&self) -> Layout {
        Layout {
            block: self.block,
            cells: self.cells.is_some(),
        }
    }
    fn cost(&self, g: &Group) -> u64 {
        self.layout()
            .price(g.rows.iter().map(Row::positions))
            .positions
    }
    fn temporary_for(&self, steps: Steps, rows: usize, positions: u64, chunk: u64) -> Option<u64> {
        let Some(table) = &self.calibration else {
            return Some(self.temporary);
        };
        let mut temp = 0;
        for &kind in steps.kinds() {
            let rows = rows - usize::from(kind == Kind::Remove);
            if rows == 0 {
                continue; // The last row leaves with its whole group.
            }
            temp = temp.max(table.transient(Shape {
                kind,
                rows,
                positions,
                chunk,
            })?)
        }
        Some(temp)
    }
    fn dense(&self, positions: u64) -> u64 {
        if self.cells.is_some() {
            0
        } else {
            positions.saturating_mul(self.bytes_per_token)
        }
    }
}
/// The operations that one price covers. Work that is over, such as reading a prompt, costs nothing.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Steps {
    /// Everything after a request starts in a group of its own.
    New,
    /// The same after it joins a running group, with the join.
    Join,
    Prefill,
    Decode,
    /// What a group may still need, for a change of the budget.
    Prefilling,
    Decoding,
}
impl Steps {
    fn kinds(self) -> &'static [Kind] {
        use Kind::*;
        match self {
            Self::New => &[Prefill, Decode],
            Self::Join => &[Prefill, Decode, Join],
            Self::Prefill => &[Prefill],
            Self::Decode => &[Decode],
            Self::Prefilling => &[Prefill, Transition, Decode, Remove],
            Self::Decoding => &[Decode, Remove],
        }
    }
}
impl Group {
    fn prefilling(&self) -> bool {
        self.rows.iter().any(|r| r.prompt_done < r.prompt)
    }
}
/// The steps, the number of rows, the longest row and the tokens of a step.
type PriceKey = (Steps, usize, usize, u64);
/// Temporary memory for one decision. The table is searched once for each measured size,
/// because all lengths between two measured ones have the same price.
struct Prices<'a> {
    cfg: &'a Config,
    lengths: Vec<u64>,
    known: RefCell<HashMap<PriceKey, Option<u64>>>,
}
impl<'a> Prices<'a> {
    fn new(cfg: &'a Config) -> Self {
        let table = cfg.calibration.iter().flat_map(|table| &table.0);
        let mut lengths: Vec<_> = table.map(|(shape, _)| shape.positions).collect();
        lengths.sort_unstable();
        lengths.dedup();
        Self {
            cfg,
            lengths,
            known: RefCell::default(),
        }
    }
    fn temporary(&self, steps: Steps, rows: usize, positions: u64, chunk: u64) -> Option<u64> {
        let size = self.lengths.partition_point(|&n| n < positions);
        *self
            .known
            .borrow_mut()
            .entry((steps, rows, size, chunk))
            .or_insert_with(|| self.cfg.temporary_for(steps, rows, positions, chunk))
    }
    fn of_group(&self, steps: Steps, group: &Group, chunk: u64) -> Option<u64> {
        let longest = group.rows.iter().map(Row::positions).max()?;
        self.temporary(steps, group.rows.len(), longest, chunk)
    }
    /// The next step of a group, which is prefill while any prompt is unread.
    fn step(&self, group: &Group, chunk: u64) -> Option<u64> {
        let steps = if group.prefilling() {
            Steps::Prefill
        } else {
            Steps::Decode
        };
        self.of_group(steps, group, chunk)
    }
    /// The steps a group still needs. One that cannot run must not hold back the others.
    fn lifetime(&self, group: &Group, chunk: u64) -> u64 {
        let steps = if group.prefilling() {
            Steps::New
        } else {
            Steps::Decode
        };
        self.of_group(steps, group, chunk).unwrap_or_default()
    }
    /// Everything that the reserved work may still do. None if a part was never measured.
    fn everything(&self, groups: &[Group], chunk: u64) -> Option<u64> {
        groups.iter().try_fold(0, |t, g| {
            let steps = if g.prefilling() {
                Steps::Prefilling
            } else {
                Steps::Decoding
            };
            Some(t.max(self.of_group(steps, g, chunk)?))
        })
    }
}
/// Cache and temporary memory of each group, so that a candidate only prices the one it changes.
struct Held(Vec<(u64, u64)>);
impl Held {
    fn new(prices: &Prices, groups: &[Group], chunk: u64) -> Self {
        let price = |g| (prices.cfg.cost(g), prices.lifetime(g, chunk));
        Self(groups.iter().map(price).collect())
    }
}
#[derive(Clone, Copy)]
struct View<'a> {
    prices: &'a Prices<'a>,
    cfg: &'a Config,
    pool: Pool,
    chunk: u64,
    idle: bool,
}
impl<'a> View<'a> {
    fn new(prices: &'a Prices<'a>, used: u64, live: u64) -> Self {
        let cfg = prices.cfg;
        Self {
            prices,
            cfg,
            pool: Pool {
                used,
                live,
                budget: cfg.budget,
                baseline: cfg.baseline,
            },
            chunk: cfg.chunk,
            idle: false,
        }
    }
    fn idle(self) -> Self {
        Self {
            idle: true,
            ..Self::new(self.prices, self.pool.baseline, 0)
        }
    }
    // Fractions are compared with cross products, so ties are stable across platforms.
    fn score(self, k: u64, t: u64) -> Option<Vec<Ratio>> {
        let mut parts = Vec::new();
        let mut check = |amount: u64, budget: u64| {
            if amount > budget {
                return None;
            }
            parts.push(Ratio(amount, budget.max(1)));
            Some(())
        };
        check(self.pool.peak(self.cfg.dense(k), t), self.pool.budget)?;
        if let Some(limit) = self.cfg.cells {
            check(k, limit)?;
        }
        for &(mut pool, bpt) in &self.cfg.extra_pools {
            if self.idle {
                pool.used = pool.baseline;
                pool.live = 0
            }
            check(pool.peak(k.saturating_mul(bpt), 0), pool.budget)?;
        }
        parts.sort_unstable_by(|a, b| b.cmp(a));
        Some(parts)
    }
    fn score_held(
        self,
        mut interactive: u64,
        other: u64,
        mut temp: u64,
        reserve: bool,
    ) -> Option<Vec<Ratio>> {
        let tokens = self.cfg.reserve_tokens;
        if reserve && tokens > 0 {
            interactive = interactive.max(self.cfg.layout().price([tokens]).positions);
            temp = temp.max(self.prices.temporary(Steps::New, 1, tokens, self.chunk)?);
        }
        self.score(interactive.checked_add(other)?, temp)
    }
}
impl View<'_> {
    /// The row fits in a new group beside nothing else, without using the interactive reserve.
    fn servable(self, row: &Row) -> bool {
        let k = self.cfg.layout().price([row.positions()]).positions;
        row.class == I
            || self
                .prices
                .temporary(Steps::New, 1, row.positions(), self.chunk)
                .is_some_and(|t| {
                    self.score(k, t).is_some() && self.score_held(0, k, t, true).is_some()
                })
    }
}
#[derive(Debug, Clone, Copy, Eq)]
struct Ratio(u64, u64);
impl PartialEq for Ratio {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}
impl PartialOrd for Ratio {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Ratio {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        (self.0 as u128 * o.1 as u128).cmp(&(o.0 as u128 * self.1 as u128))
    }
}

/// Hypothetical budget for the primary pool. Active rows remain charged,
/// including paused groups. Missing calibration is never reported as zero.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Preview {
    pub projected_peak: Option<u64>,
    pub safe: bool,
    pub blockers: Vec<u64>,
}

pub fn preview(cfg: &Config, groups: &[Group], used: u64, live: u64, budget: u64) -> Preview {
    let prices = Prices::new(cfg);
    let mut view = View::new(&prices, used, live);
    view.pool.budget = budget;
    let positions = groups
        .iter()
        .try_fold(0u64, |sum, g| sum.checked_add(cfg.cost(g)));
    let pricing = positions.zip(prices.everything(groups, cfg.chunk.max(cfg.constrained_chunk)));
    let projected_peak = pricing.map(|(k, t)| view.pool.peak(cfg.dense(k), t));
    let safe = pricing.is_some_and(|(k, t)| view.score(k, t).is_some());
    let mut blockers = Vec::new();
    if !safe {
        blockers.extend(groups.iter().flat_map(|g| g.rows.iter().map(|r| r.id)));
        blockers.sort_unstable();
    }
    Preview {
        projected_peak,
        safe,
        blockers,
    }
}

pub fn fits(cfg: &Config, groups: &[Group], used: u64, live: u64) -> bool {
    preview(cfg, groups, used, live, cfg.budget).safe
}
fn place(
    view: View<'_>,
    groups: &[Group],
    held: &Held,
    row: &Row,
    confined: bool,
) -> Result<(Group, usize, u64), Reason> {
    let cfg = view.cfg;
    let reserved_rows = if cfg.max_active >= 2 {
        cfg.max_active.div_ceil(8)
    } else {
        0
    };
    let reserved_groups = usize::from(cfg.max_groups >= 2);
    let rows: usize = groups.iter().map(|g| g.rows.len()).sum();
    let others = groups.iter().filter(|g| g.class() != I);
    let noninteractive = row.class != I;
    if rows >= cfg.max_active {
        return Err(Reason::WaitRowSlot);
    }
    if noninteractive
        && others.clone().map(|g| g.rows.len()).sum::<usize>() >= cfg.max_active - reserved_rows
    {
        return Err(Reason::WaitInteractiveReserve);
    }
    let reserve_blocked =
        noninteractive && others.clone().count() >= cfg.max_groups - reserved_groups;
    let background_full = row.class == B
        && groups.iter().filter(|g| g.class() == B).count()
            >= cfg.max_groups.saturating_sub(2).max(1);
    let mut refusal = if reserve_blocked && groups.len() < cfg.max_groups && !background_full {
        Reason::WaitInteractiveReserve
    } else {
        Reason::WaitGroupSlot
    };
    let mut priced = false;
    let new_id = groups
        .iter()
        .map(|g| g.id)
        .max()
        .unwrap_or_default()
        .checked_add(1)
        .ok_or(Reason::WaitGroupSlot)?;
    (0..=groups.len())
        .filter_map(|index| {
            let new = index == groups.len();
            if new {
                if groups.len() >= cfg.max_groups || reserve_blocked || background_full {
                    return None;
                }
            } else if groups[index].class() != row.class || groups[index].paused {
                return None;
            }
            let before: &[Row] = if new { &[] } else { &groups[index].rows };
            let lengths = || before.iter().chain([row]).map(Row::positions);
            let charge = cfg.layout().price(lengths());
            let padding = Ratio(charge.wasted, charge.positions.max(1));
            if padding > Ratio(cfg.max_padding_percent, 100) {
                if !priced {
                    refusal = Reason::WaitPadding;
                }
                return None;
            }
            if !priced {
                refusal = Reason::WaitMemory;
                priced = true;
            }
            let steps = if new { Steps::New } else { Steps::Join };
            let own =
                view.prices
                    .temporary(steps, before.len() + 1, lengths().max()?, view.chunk)?;
            let mut temp = own;
            let (mut interactive, mut other) = (0u64, 0u64);
            let mut add = |class, cost| {
                let sum = if class == I {
                    &mut interactive
                } else {
                    &mut other
                };
                *sum = sum.checked_add(cost)?;
                Some(())
            };
            add(row.class, charge.positions)?;
            for (_, (group, (cost, temporary))) in groups
                .iter()
                .zip(&held.0)
                .enumerate()
                .filter(|(i, _)| *i != index)
            {
                add(group.class(), *cost)?;
                temp = temp.max(*temporary);
            }
            let score = view.score_held(interactive, other, temp, false)?;
            if confined {
                // Only interactive requests are confined, so this one counts too.
                let mine = groups.iter().filter(|g| g.class() == I);
                if mine.clone().count() + usize::from(new) > reserved_groups
                    || mine.map(|g| g.rows.len()).sum::<usize>() + 1 > reserved_rows
                    || interactive > cfg.layout().price([cfg.reserve_tokens]).positions
                {
                    refusal = Reason::WaitProtectedRequest;
                    return None;
                }
            }
            if noninteractive
                && !groups.is_empty()
                && view.score_held(interactive, other, temp, true).is_none()
            {
                refusal = Reason::WaitInteractiveReserve;
                return None;
            }
            let id = if new { new_id } else { groups[index].id };
            let comfortable = !new && score[0] <= Ratio(cfg.comfort_percent, 100);
            let key = if comfortable {
                (false, vec![padding], id)
            } else {
                (true, score, id)
            };
            Some((key, index, own))
        })
        .min_by(|a, b| a.0.cmp(&b.0))
        .map(|(_, index, own)| {
            let mut group = groups.get(index).cloned().unwrap_or(Group {
                id: new_id,
                last_step: 0,
                paused: false,
                rows: vec![],
            });
            group.rows.push(row.clone());
            (group, index, own)
        })
        .ok_or(refusal)
}

fn victim(cfg: &Config, groups: &[Group]) -> Option<u64> {
    groups
        .iter()
        .flat_map(|g| {
            g.rows.iter().map(move |row| {
                let remaining = cfg
                    .layout()
                    .price(g.rows.iter().filter(|r| r.id != row.id).map(Row::positions))
                    .positions;
                (row.class, cfg.cost(g) - remaining, (row.admitted, row.id))
            })
        })
        .max()
        .map(|(_, _, (_, id))| id)
}

#[allow(clippy::too_many_arguments)]
pub fn decide(
    cfg: &Config,
    groups: &[Group],
    waiting: &[Row],
    cursor: usize,
    pressure: Pressure,
    used: u64,
    live: u64,
    now_ms: u64,
) -> Decision {
    decide_with_deadline(
        cfg,
        groups,
        waiting,
        cursor,
        pressure,
        used,
        live,
        now_ms,
        |r| cfg.deadline(r.class, r.arrival_ms),
    )
}
impl Config {
    pub(crate) fn deadline(&self, class: Class, now: u64) -> u64 {
        now.saturating_add(
            self.timeout_ms[match class {
                I => 0,
                N => 1,
                B => 2,
            }],
        )
    }
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn decide_with_deadline(
    cfg: &Config,
    groups: &[Group],
    waiting: &[Row],
    cursor: usize,
    pressure: Pressure,
    used: u64,
    live: u64,
    now_ms: u64,
    deadline: impl Fn(&Row) -> u64,
) -> Decision {
    let cursor = cursor % CYCLE.len();
    let small = cfg.chunk.min(cfg.constrained_chunk);
    let prices = Prices::new(cfg);
    let mut view = View::new(&prices, used, live);
    if pressure.level() == Pressure::Constrained {
        view.chunk = small
    }
    let mut plan = Decision {
        cursor,
        chunk: view.chunk,
        ..Default::default()
    };
    let mut groups = groups.to_vec();
    groups.retain(|g| !g.rows.is_empty());
    let mut ordered = waiting.to_vec();
    ordered.sort_by_key(Row::age);
    ordered.retain(|row| {
        let expired = now_ms >= deadline(row);
        plan.reasons.insert(
            row.id,
            if expired {
                Reason::Expired
            } else {
                Reason::WaitPressure
            },
        );
        if expired {
            plan.expires.push(row.id)
        }
        !expired
    });
    if pressure == Pressure::Critical {
        plan.victim = victim(cfg, &groups);
        if let Some(id) = plan.victim {
            plan.reasons.insert(id, Reason::CanceledPressure);
        }
        return plan;
    }
    if pressure == Pressure::Unknown {
        return plan;
    }
    let mut queue = Vec::with_capacity(ordered.len());
    let reserve = if cfg.reserve_tokens == 0 {
        Some((0, 0))
    } else {
        prices
            .temporary(Steps::New, 1, cfg.reserve_tokens, cfg.chunk)
            .map(|peak| (cfg.layout().price([cfg.reserve_tokens]).positions, peak))
    };
    for row in ordered {
        let (positions, temporary) = match idle_cost(&prices, &row) {
            Ok(cost) => cost,
            Err(required) => {
                plan.rejected.push(row.id);
                plan.reasons.insert(row.id, Reason::RejectBudget);
                if let Requirement::Budget { primary, .. } = required {
                    plan.minimum_budget.push((row.id, primary));
                }
                plan.required.insert(row.id, required);
                continue;
            }
        };
        let exclusive = row.class != I
            && reserve
                .and_then(|(extra, peak)| {
                    view.idle()
                        .score(positions.checked_add(extra)?, temporary.max(peak))
                })
                .is_none();
        queue.push((row, exclusive, false));
    }
    let rank = |class| {
        (0..CYCLE.len())
            .find(|i| CYCLE[(cursor + i) % CYCLE.len()] == class)
            .unwrap()
    };
    queue.sort_by_key(|(r, _, _)| (rank(r.class), r.age()));
    // Refusing a candidate only sets its tried flag. Until admission the
    // oldest protected row cannot change, even if it was already tried.
    let oldest = |queue: &[(Row, bool, bool)]| {
        queue
            .iter()
            .enumerate()
            .filter(|(_, (r, exclusive, _))| !exclusive && r.bypasses >= cfg.protect_after_bypasses)
            .min_by_key(|(_, (r, _, _))| r.age())
            .map(|(i, _)| i)
    };
    let mut protected = oldest(&queue);
    let mut held = Held::new(&prices, &groups, view.chunk);
    let mut pending = 0;
    let mut interactive = 0;
    while pressure != Pressure::Constrained && (!pressure.is_trial() || plan.admit.is_empty()) {
        while pending < queue.len() && queue[pending].2 {
            pending += 1
        }
        if pending == queue.len() {
            break;
        }
        let first = protected.filter(|&i| !queue[i].2);
        let mut idx = first.unwrap_or(pending);
        // On an idle engine, work that would use the reserve lets interactive work go first.
        if first.is_none() && groups.is_empty() && !view.servable(&queue[idx].0) {
            while interactive < queue.len()
                && (queue[interactive].0.class != I || queue[interactive].2)
            {
                interactive += 1
            }
            if interactive < queue.len() {
                idx = interactive
            }
        }
        queue[idx].2 = true;
        let row = &queue[idx].0;
        if queue[idx].1 && !groups.is_empty() {
            plan.exclusive.push(row.id);
            plan.reasons.insert(row.id, Reason::WaitExclusive);
            continue;
        }
        let confined = protected.is_some_and(|i| queue[i].0.age() < row.age());
        if confined && (row.class != I || queue[protected.unwrap()].0.class == I) {
            plan.reasons.insert(row.id, Reason::WaitProtectedRequest);
            continue;
        }
        let (group, index, temporary) = match place(view, &groups, &held, row, confined) {
            Ok(placed) => placed,
            Err(reason) => {
                plan.reasons.insert(row.id, reason);
                continue;
            }
        };
        plan.reasons.insert(
            row.id,
            if index < groups.len() {
                Reason::AdmittedJoin
            } else {
                Reason::AdmittedNewGroup
            },
        );
        plan.admit.push((row.id, group.id));
        let cost = (cfg.cost(&group), temporary);
        if index < groups.len() {
            (groups[index], held.0[index]) = (group, cost);
        } else {
            groups.push(group);
            held.0.push(cost);
        }
        let age = queue.remove(idx).0.age();
        for (older, _, _) in &mut queue {
            if older.age() < age {
                older.bypasses = older.bypasses.saturating_add(1)
            }
        }
        // Removal shifts subsequent indices and can protect an older row.
        protected = oldest(&queue);
    }
    plan.bypasses = queue
        .iter()
        .filter(|q| q.0.bypasses != 0)
        .map(|q| (q.0.id, q.0.bypasses))
        .collect();
    // One group that does not fit must not hold back another that does.
    let held = held
        .0
        .iter()
        .try_fold(0u64, |sum, (cost, _)| sum.checked_add(*cost));
    let step_fits = |g: &Group, chunk| {
        held.zip(prices.step(g, chunk))
            .is_some_and(|(k, t)| view.score(k, t).is_some())
    };
    groups.retain(|g| !g.paused);
    groups.sort_by_key(|g| (g.last_step, g.id));
    for offset in 0..CYCLE.len() {
        let turn = (cursor + offset) % CYCLE.len();
        for g in groups.iter().filter(|g| g.class() == CYCLE[turn]) {
            if let Some(chunk) = [view.chunk, small].into_iter().find(|&c| step_fits(g, c)) {
                plan.next = Some(g.id);
                plan.chunk = chunk;
                plan.cursor = (turn + 1) % CYCLE.len();
                return plan;
            }
        }
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(id: u64, class: Class, prompt: u64) -> Row {
        Row {
            id,
            class,
            prompt,
            reply: 0,
            arrival_ms: 0,
            bypasses: 0,
            admitted: 0,
            prompt_done: 0,
        }
    }
    fn group(row: Row) -> Group {
        Group {
            id: row.id,
            rows: vec![row],
            last_step: 0,
            paused: false,
        }
    }
    fn run(cfg: &Config, groups: &[Group], waiting: &[Row]) -> Decision {
        decide(cfg, groups, waiting, 0, Pressure::Normal, 0, 0, 0)
    }
    #[test]
    fn a_group_that_does_not_fit_does_not_stop_the_others() {
        let shape = |rows, positions| {
            [
                Kind::Prefill,
                Kind::Decode,
                Kind::Join,
                Kind::Remove,
                Kind::Transition,
            ]
            .map(|kind| Shape {
                kind,
                rows,
                chunk: 256,
                positions,
            })
        };
        let table = shape(1, 1024).map(|s| (s, 300 * MIB)).into_iter();
        let table = table.chain(shape(1, 8192).map(|s| (s, 3000 * MIB)));
        let cfg = Config {
            budget: 4096 * MIB,
            calibration: Some(Calibration(table.collect())),
            ..Default::default()
        };
        let (large, small) = (group(row(1, I, 8000)), group(row(2, N, 1000)));
        let plan = run(&cfg, &[large.clone(), small.clone()], &[]);
        assert_eq!((plan.next, plan.cursor), (Some(2), 2));
        assert_eq!(run(&cfg, &[large], &[]).next, None);
    }
    #[test]
    fn paused_groups_take_no_rows_and_no_turns() {
        let cfg = Config::default();
        let mut stopped = group(row(1, I, 500));
        stopped.paused = true;
        let other = group(row(2, N, 500));
        let plan = run(&cfg, &[stopped.clone(), other], &[row(3, I, 500)]);
        assert_eq!(plan.admit, [(3, 3)]);
        assert_eq!(plan.next, Some(3));
        assert_eq!(run(&cfg, &[stopped], &[]).next, None);
    }
    #[test]
    fn the_victim_is_the_last_one_admitted() {
        let cfg = Config::default();
        let mut early = row(1, B, 500);
        (early.arrival_ms, early.admitted) = (9, 1);
        let mut late = row(2, B, 500);
        (late.arrival_ms, late.admitted) = (3, 2);
        assert_eq!(victim(&cfg, &[group(early), group(late)]), Some(2));
    }
    #[test]
    fn fcfs_ties_and_padding_boundary() {
        let cfg = Config::default();
        let d = run(&cfg, &[], &[row(2, N, 256), row(1, N, 512)]);
        assert_eq!(d.admit, [(1, 1), (2, 1)]);
        assert_eq!(
            run(&cfg, &[group(row(1, N, 768))], &[row(2, N, 256)]).admit,
            [(2, 2)]
        );
    }
    #[test]
    fn tight_memory_changes_placement() {
        let groups = [group(row(1, I, 768))];
        let waiting = [row(2, I, 512)];
        let mut cfg = Config::default();
        assert_eq!(run(&cfg, &groups, &waiting).admit, [(2, 1)]);
        cfg.budget = 2700 * MIB;
        assert_eq!(run(&cfg, &groups, &waiting).admit, [(2, 2)]);
    }
    #[test]
    fn protect_after_eight_and_keep_interactive_reserve() {
        let mut old = row(1, B, 4096);
        old.bypasses = 8;
        let groups = [group(row(5, B, 256))];
        let plan = run(
            &Config::default(),
            &groups,
            &[old, row(2, N, 256), row(3, I, 256)],
        );
        assert_eq!(plan.admit, [(3, 6)]);
    }
    #[test]
    fn exclusive_only_when_idle() {
        let cfg = Config {
            budget: 2700 * MIB,
            ..Config::default()
        };
        let job = [row(1, B, 4096)];
        assert_eq!(run(&cfg, &[], &job).admit, [(1, 1)]);
        assert_eq!(run(&cfg, &[group(row(2, I, 512))], &job).exclusive, [1]);
    }
    #[test]
    fn weighted_cycle_and_rotation() {
        let cfg = Config::default();
        let mut groups = [
            group(row(1, I, 512)),
            group(row(2, B, 512)),
            group(row(3, I, 512)),
        ];
        let mut cursor = 0;
        for (step, expected) in [1, 3, 2, 1, 3].into_iter().enumerate() {
            let d = decide(&cfg, &groups, &[], cursor, Pressure::Normal, 0, 0, 0);
            assert_eq!(d.next, Some(expected));
            groups[expected as usize - 1].last_step = step as u64 + 1;
            cursor = d.cursor;
        }
    }
    #[test]
    fn critical_unknown_constrained_and_trial() {
        let cfg = Config::default();
        let groups = [
            group(row(1, B, 512)),
            group(row(2, B, 768)),
            group(row(3, I, 8192)),
        ];
        let plan = |p| decide(&cfg, &groups, &[], 0, p, 0, 0, 0);
        assert_eq!(plan(Pressure::Critical).victim, Some(2));
        assert_eq!(plan(Pressure::Unknown).next, None);
        assert_eq!(plan(Pressure::Constrained).chunk, 64);
        let mut state = Recovery::default();
        let mut sample =
            |ms, pct| state.update(ms, Some(pct), false, true, Pressure::Normal, false);
        assert_eq!(sample(0, 10), Pressure::Constrained);
        for t in 1..=4 {
            assert_eq!(sample(t * 250, 20), Pressure::Constrained)
        }
        assert_eq!(sample(1250, 20), Pressure::Trial);
        assert_eq!(sample(1300, 12), Pressure::Constrained);
        assert_eq!(sample(61300, 16), Pressure::ConstrainedTrial);
        for t in 1..=4 {
            assert_eq!(sample(61300 + t * 250, 20), Pressure::ConstrainedTrial)
        }
        assert_eq!(sample(62550, 20), Pressure::Trial);
        assert_eq!(Pressure::Trial.level(), Pressure::Normal);
    }
    #[test]
    fn reject_if_any_pool_too_small() {
        let pool = Pool {
            budget: 512 * MIB,
            baseline: 100 * MIB,
            used: 0,
            live: 0,
        };
        let cfg = Config {
            extra_pools: vec![(pool, MIB)],
            ..Config::default()
        };
        assert_eq!(run(&cfg, &[], &[row(1, I, 512)]).rejected, [1]);
        let cfg = Config {
            cells: Some(511),
            ..Config::default()
        };
        assert_eq!(run(&cfg, &[], &[row(1, I, 512)]).rejected, [1]);
    }
    #[test]
    fn randomized_replay_budget_and_reserves() {
        let mut seed = 1234u64;
        for _ in 0..200 {
            let mut next = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                seed >> 32
            };
            let cfg = Config {
                budget: (2600 + next() % 1200) * MIB,
                ..Config::default()
            };
            let jobs: Vec<_> = (0..15)
                .map(|id| row(id, [I, N, B][next() as usize % 3], next() % 12000 + 1))
                .collect();
            let d = run(&cfg, &[], &jobs);
            assert_eq!(d, run(&cfg, &[], &jobs));
            let mut groups = Vec::new();
            for (id, g) in d.admit {
                let r = jobs[id as usize].clone();
                if g as usize > groups.len() {
                    groups.push(Group {
                        id: g,
                        rows: Vec::new(),
                        last_step: 0,
                        paused: false,
                    })
                }
                groups[g as usize - 1].rows.push(r);
                assert!(fits(&cfg, &groups, 0, 0));
                assert!(groups.len() <= 3);
                assert!(groups.iter().filter(|g| g.class() != I).count() <= 2);
                assert!(
                    groups
                        .iter()
                        .flat_map(|g| &g.rows)
                        .filter(|r| r.class != I)
                        .count()
                        <= 7
                );
            }
        }
    }

    #[test]
    fn replay_reasons_survive_json() {
        let mut snapshot = Snapshot {
            config: Config {
                max_groups: 1,
                ..Default::default()
            },
            waiting: vec![row(1, N, 256), row(2, N, 256), row(3, N, 4096)],
            ..Default::default()
        };
        let plan = snapshot.replay();
        assert_eq!(plan.reasons[&1], Reason::AdmittedNewGroup);
        assert_eq!(plan.reasons[&2], Reason::AdmittedJoin);
        assert_eq!(plan.reasons[&3], Reason::WaitPadding);
        let restored = Snapshot::from_json(&snapshot.to_json().unwrap()).unwrap();
        assert_eq!(restored.replay(), plan);
        assert_eq!(
            serde_json::from_str::<Decision>(&serde_json::to_string(&plan).unwrap()).unwrap(),
            plan
        );
        snapshot.pressure = Pressure::Unknown;
        assert_eq!(snapshot.replay().reasons[&1], Reason::WaitPressure);
        snapshot.now_ms = 120000;
        assert_eq!(snapshot.replay().reasons[&2], Reason::Expired);
    }

    #[test]
    fn alone_distinguishes_calibration_from_cell_shortfall() {
        let job = row(1, N, 512);
        let mut cfg = Config {
            cells: Some(256),
            ..Default::default()
        };
        assert_eq!(
            check_alone(&cfg, &job),
            Some(Requirement::Budget {
                primary: 2560 * MIB,
                cells: Some(512),
                extra: vec![]
            })
        );
        cfg.cells = Some(512);
        assert_eq!(check_alone(&cfg, &job), None);
        cfg.calibration = Some(Calibration::default());
        assert_eq!(check_alone(&cfg, &job), Some(Requirement::Uncalibrated));
        let d = run(&cfg, &[], &[job]);
        assert_eq!(d.reasons[&1], Reason::RejectBudget);
        assert_eq!(d.required[&1], Requirement::Uncalibrated);
    }
}
