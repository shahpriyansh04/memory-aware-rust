//! Lets the Python tests call this crate inside their own process. tests/rust_bridge.py uses it.
//! One JSON request in, one JSON answer out. It only passes calls on and adds no behavior.
use memory_aware::{
    calibration::parse_table,
    engine::Backend,
    llama::Runtime,
    memory::{Calibration, Layout, Pool, Shape},
    platform::{self, Level, Native, Platform},
    policy::{Config, Pressure, Recovery, Row, Snapshot, check_alone},
    protocol::Model,
    security,
    worker::new_text,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    ffi::{CStr, CString, c_char},
    path::PathBuf,
    sync::{LazyLock, Mutex},
};

#[derive(Deserialize)]
#[serde(tag = "call", rename_all = "snake_case")]
enum Call {
    Load {
        model: Model,
        budget: u64,
    },
    Close {
        device: u64,
    },
    Insert {
        device: u64,
        group: u64,
        id: u64,
        prompt: Vec<u32>,
        reply: u64,
        sampling: (f32, f32),
        stop: Vec<u32>,
    },
    Step {
        device: u64,
        group: u64,
        chunk: u64,
    },
    Remove {
        device: u64,
        group: u64,
        id: u64,
    },
    EndTokens {
        device: u64,
    },
    Measure {
        device: u64,
    },
    ReleaseUnused {
        device: u64,
    },
    Render {
        device: u64,
        messages: Vec<(String, String)>,
    },
    Decode {
        device: u64,
        tokens: Vec<u32>,
    },
    NewText {
        full: String,
        shown: usize,
    },
    Machine,
    Sensor,
    Sample {
        sensor: u64,
    },
    WritePrivate {
        path: PathBuf,
        data: Vec<u8>,
    },
    IsPrivate {
        path: PathBuf,
    },
    StopProcess {
        pid: u32,
        grace_s: f64,
    },
    Decide {
        state: String,
    },
    CheckAlone {
        config: Config,
        row: Row,
    },
    Recover {
        recovery: Recovery,
        now: u64,
        available: Option<u8>,
        stale: bool,
        within: bool,
        native: Pressure,
        trial_admitted: bool,
    },
    Price {
        layout: (u64, bool),
        rows: Vec<u64>,
    },
    Peak {
        pool: Pool,
        cache: u64,
        temporary: u64,
    },
    Transient {
        table: Calibration,
        shape: Shape,
    },
    Learn {
        table: Calibration,
        shape: Shape,
        pool: Pool,
        reserved: u64,
        active: u64,
        peak: u64,
    },
    ParseTable {
        text: String,
    },
}

#[derive(Default)]
struct State {
    next: u64,
    devices: HashMap<u64, Runtime>,
    sensors: HashMap<u64, Native>,
}
impl State {
    fn id(&mut self) -> u64 {
        self.next += 1;
        self.next
    }
    fn device(&mut self, id: u64) -> Result<&mut Runtime, String> {
        self.devices.get_mut(&id).ok_or("closed device".into())
    }
}
static STATE: LazyLock<Mutex<State>> = LazyLock::new(Default::default);

fn run(call: Call) -> Result<Value, String> {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let text = |e: serde_json::Error| e.to_string();
    Ok(match call {
        Call::Load { model, budget } => {
            let device = Runtime::load(&model, budget)?;
            let facts = json!({"context": device.context(), "block": device.block_tokens(),
                "bytes_per_token": device.bytes_per_token(), "cells": device.cells()});
            let id = state.id();
            state.devices.insert(id, device);
            json!([id, facts])
        }
        Call::Close { device } => {
            state.devices.remove(&device);
            Value::Null
        }
        Call::Insert {
            device,
            group,
            id,
            prompt,
            reply,
            sampling,
            stop,
        } => {
            state
                .device(device)?
                .insert_until(group, id, &prompt, reply, sampling, stop)?;
            Value::Null
        }
        Call::Step {
            device,
            group,
            chunk,
        } => {
            let rows = state.device(device)?.step(group, chunk)?;
            let rows = rows
                .into_iter()
                .map(|r| json!([r.id, r.consumed, r.tokens, r.finish]));
            rows.collect()
        }
        Call::Remove { device, group, id } => {
            state.device(device)?.remove(group, id)?;
            Value::Null
        }
        Call::EndTokens { device } => json!(state.device(device)?.end_tokens()?),
        Call::Measure { device } => json!(state.device(device)?.measurements()),
        Call::ReleaseUnused { device } => {
            state.device(device)?.release_unused()?;
            Value::Null
        }
        Call::Render { device, messages } => json!(state.device(device)?.render(&messages)?),
        Call::Decode { device, tokens } => json!(state.device(device)?.decode(&tokens)?),
        Call::NewText { full, mut shown } => {
            let text = new_text(&full, &mut shown).unwrap_or_default();
            json!([text, shown])
        }
        Call::Machine => json!({"total": platform::physical_bytes(),
            "estimated": platform::estimated_pressure(), "data": platform::data_dir()}),
        Call::Sensor => {
            let id = state.id();
            state.sensors.insert(id, Native::default());
            json!(id)
        }
        Call::Sample { sensor } => {
            let sensor = state.sensors.get_mut(&sensor).ok_or("unknown sensor")?;
            let now = sensor.now_ms();
            let seen = sensor.sample();
            let signal = seen.signal.map(|(at, level)| {
                let level = match level {
                    Level::Normal => "normal",
                    Level::Warning => "constrained",
                    Level::Critical => "critical",
                };
                json!([now.saturating_sub(at), level])
            });
            json!({"footprint": seen.footprint, "available": seen.available, "signal": signal})
        }
        Call::WritePrivate { path, data } => {
            security::write_private(&path, &data)?;
            Value::Null
        }
        Call::IsPrivate { path } => json!(security::is_private(&path)),
        Call::StopProcess { pid, grace_s } => {
            platform::stop_process(pid, grace_s).map_err(|e| e.to_string())?;
            Value::Null
        }
        Call::Decide { state } => {
            serde_json::to_value(Snapshot::from_json(&state).map_err(text)?.replay())
                .map_err(text)?
        }
        Call::CheckAlone { config, row } => json!(check_alone(&config, &row)),
        Call::Recover {
            mut recovery,
            now,
            available,
            stale,
            within,
            native,
            trial_admitted,
        } => {
            recovery.update(now, available, stale, within, native, trial_admitted);
            json!(recovery)
        }
        Call::Price {
            layout: (block, cells),
            rows,
        } => {
            let charge = Layout { block, cells }.price(rows);
            json!([charge.positions, charge.wasted])
        }
        Call::Peak {
            pool,
            cache,
            temporary,
        } => json!([pool.peak(cache, temporary), pool.minimum(cache, temporary)]),
        Call::Transient { table, shape } => json!(table.transient(shape)),
        Call::Learn {
            mut table,
            shape,
            pool,
            reserved,
            active,
            peak,
        } => {
            let seen = table.learn(shape, pool.base(reserved), active, peak);
            json!([seen, table])
        }
        Call::ParseTable { text } => json!(parse_table(text.as_bytes())?),
    })
}

/// # Safety
/// `request` must be a valid C string. Free the answer with `bridge_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bridge_call(request: *const c_char) -> *mut c_char {
    // SAFETY: promised by the caller.
    let request = unsafe { CStr::from_ptr(request) }.to_bytes();
    let answer = std::panic::catch_unwind(|| {
        serde_json::from_slice(request)
            .map_err(|e| format!("bad request: {e}"))
            .and_then(run)
    });
    let answer = match answer {
        Ok(Ok(value)) => json!({ "value": value }),
        Ok(Err(problem)) => json!({ "error": problem }),
        Err(_) => json!({"error": "panic"}),
    };
    // JSON escapes zero bytes, so this cannot fail.
    CString::new(answer.to_string())
        .unwrap_or_default()
        .into_raw()
}
/// # Safety
/// `answer` must come from `bridge_call` and must not be used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bridge_free(answer: *mut c_char) {
    // SAFETY: promised by the caller.
    drop(unsafe { CString::from_raw(answer) });
}
