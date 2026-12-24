//! Transport-independent entry point for gateway startup and health probes.
use crate::{ROUTES, protocol::Message, supervisor::Supervisor};
use std::{io, path::Path};
pub struct Gateway {
    pub worker: Supervisor,
}
impl Gateway {
    pub fn start(binary: impl AsRef<Path>, load: Message) -> io::Result<Self> {
        Ok(Self {
            worker: Supervisor::start(binary, load)?,
        })
    }
    pub fn probe(&self, path: &str) -> u16 {
        probe(path, self.worker.ready())
    }
}
pub fn probe(path: &str, ready: bool) -> u16 {
    match path {
        p if !ROUTES.contains(&p) => 404,
        "/readyz" if !ready => 503,
        _ => 200,
    }
}

use serde_json::json;
use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

struct Health {
    state: Arc<Mutex<String>>,
    stop: Arc<AtomicBool>,
    server: Option<thread::JoinHandle<()>>,
    port: u16,
}
impl Health {
    fn listen(port: u16) -> io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port))?;
        let port = listener.local_addr()?.port();
        listener.set_nonblocking(true)?;
        let state = Arc::new(Mutex::new(String::from("loading")));
        let stop = Arc::new(AtomicBool::new(false));
        let done = stop.clone();
        let current = state.clone();
        let server = thread::Builder::new()
            .name("gateway-health".into())
            .spawn(move || {
                while !done.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((client, _)) => {
                            let snapshot = current.lock().unwrap().clone();
                            let _ = respond(client, &snapshot);
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(10))
                        }
                        Err(_) => break,
                    }
                }
            })?;
        Ok(Self {
            state,
            stop,
            server: Some(server),
            port,
        })
    }
    fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.server.take() {
            let _ = t.join();
        }
    }
}
impl Drop for Health {
    fn drop(&mut self) {
        self.shutdown()
    }
}
fn respond(mut socket: TcpStream, state: &str) -> io::Result<()> {
    socket.set_read_timeout(Some(Duration::from_millis(500)))?;
    socket.set_write_timeout(Some(Duration::from_millis(500)))?;
    let mut buf = [0; 4096];
    let mut n = 0;
    let until = std::time::Instant::now() + Duration::from_millis(500);
    while n < buf.len() && std::time::Instant::now() < until {
        let k = socket.read(&mut buf[n..])?;
        if k == 0 {
            return Ok(());
        }
        n += k;
        if buf[..n].windows(4).any(|s| s == b"\r\n\r\n") {
            break;
        }
    }
    let head = std::str::from_utf8(&buf[..n]).unwrap_or_default();
    let mut fields = head.lines().next().unwrap_or_default().split_whitespace();
    let path = if fields.next() == Some("GET") {
        fields.next().unwrap_or_default()
    } else {
        ""
    };
    let (status, header, value) = match path {
        "/healthz" => ("200 OK", "", json!({"status":"ok"})),
        "/readyz" if matches!(state, "ready" | "constrained") => {
            ("200 OK", "", json!({"status":state}))
        }
        "/readyz" => {
            let code = match state {
                "critical" => "critical_pressure",
                "draining" => "draining",
                "starting" | "loading" => "loading",
                _ => "device_unavailable",
            };
            (
                "503 Service Unavailable",
                "Retry-After: 1\r\n",
                json!({"error":{"code":code,"message":"Service unavailable"}}),
            )
        }
        _ => ("404 Not Found", "", json!({"error":{"code":"not_found"}})),
    };
    let body = value.to_string();
    write!(
        socket,
        "HTTP/1.1 {status}\r\n{header}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

/// Owns the loopback listener before any model allocation. The event loop
/// drives supervision while an independent thread handles health probes.
pub struct Service {
    pub gateway: Gateway,
    health: Health,
}
impl Service {
    pub fn start(binary: impl AsRef<Path>, load: Message, port: u16) -> io::Result<Self> {
        let health = Health::listen(port)?;
        let gateway = Gateway::start(binary, load)?;
        *health.state.lock().unwrap() = gateway.worker.state().into();
        Ok(Self { gateway, health })
    }
    pub fn port(&self) -> u16 {
        self.health.port
    }
    pub fn next_event(&mut self) -> io::Result<Message> {
        let event = self.gateway.worker.next_event();
        *self.health.state.lock().unwrap() = self.gateway.worker.state().into();
        event
    }
    pub fn stop(&mut self, grace_s: f64) -> io::Result<()> {
        *self.health.state.lock().unwrap() = "draining".into();
        self.gateway.worker.stop(grace_s)?;
        self.health.shutdown();
        Ok(())
    }
}
