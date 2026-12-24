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
