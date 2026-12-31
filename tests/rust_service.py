"""A pytest plugin that lets the service tests of the Python repository start the Rust service.

tests/final.py loads it. The tests, their limits and their helpers stay as they are.
"""

import importlib.util
import os
from pathlib import Path
import sys

BINARY = "RUST_SERVICE_BINARY"
HOME = "RUST_SERVICE_HOME"
"""Stands for the user's folders in tests with a real model, and keeps the measured memory."""


def data_folder(home):
    """As in src/platform.rs."""
    if sys.platform == "darwin":
        return home / "Library/Application Support/memory-aware"
    return home / ".local/share/memory-aware"


def share_models(home, installed):
    """Both services use the same files. The catalogs pin the same revisions and digests."""
    link = data_folder(home) / "models"
    link.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not link.is_symlink():
        link.symlink_to(installed, target_is_directory=True)


def pytest_configure(config):
    if BINARY not in os.environ:
        return
    from e2e import fake_engine, service

    from engine_app.platforms.common.directories import standard_paths

    binary = Path(os.environ[BINARY])
    installed = standard_paths().models
    service.WORKER_NAMES = (f"{binary.name} worker",)
    service.REAL_HOME = Path(os.environ[HOME])

    def spawn(self, *arguments, extra=None):
        environment = self.environment(extra)
        if service.REAL_MODEL:
            share_models(self.home, installed)
        # Rust reads the simulated pressure from here, also beside a real model.
        environment[fake_engine.ROOT] = str(self.home)
        self._commands += 1
        log = self.folder / f"{self._commands:02}-{arguments[0]}.log"
        return service.Child([str(binary), *arguments], log, environment)

    service.Installation.spawn = spawn

    if not service.REAL_MODEL:
        # Without a model, Rust uses its simulated one, which needs no llama.cpp.
        find = importlib.util.find_spec
        importlib.util.find_spec = lambda name, *more: (
            find("json") if name == "llama_cpp" else find(name, *more))
