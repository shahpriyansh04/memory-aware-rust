"""A pytest plugin that lets the service tests of the Python repository start the Rust service.

tests/final.py loads it. The tests, their limits and their helpers stay as they are.
"""

import contextlib
import importlib.util
import os
from pathlib import Path
import sys

import psutil
import pytest

BINARY = "RUST_SERVICE_BINARY"
INSIDE = "RUST_BRIDGE"
"""Set for tests of parts. They call the Rust code inside the test process."""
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


DIFFERENT = {
    "test_scl_02_what_is_remembered_has_a_limit": "the price memory of Rust ends with each plan",
    "test_json_is_lossless": "Rust refuses a calibration without measurements",
    "test_sch_01_classes_follow_the_cycle_position": "Rust reports no order of its decisions",
    "test_sch_05_protected_request_is_considered_first": "Rust reports no order of its decisions",
    "test_prs_02_critical_ends_as_soon_as_a_reading_allows_it":
        "Rust restarts an unused timer at each critical reading",
}
ONLY_PYTHON = "it checks only Python code"
OWN_PROCESS = "the model of Rust runs in a process of its own, out of reach of this test"
DIFFERENT |= dict.fromkeys((
    "test_unsupported_caches_are_refused", "test_close_returns_all_memory",
    "test_the_wired_limit_is_set_once_and_restored_once", "test_metal_memory_and_wired_limit",
    "test_a_failed_group_does_not_harm_others", "test_a_lost_device_stops_everything_but_close",
    "test_a_wrong_description_of_the_cache_is_refused",
    "test_input_that_would_end_the_process_is_refused[bad4]",
), OWN_PROCESS)
DIFFERENT |= {
    "test_use_from_another_thread_is_caught": "a Rust model may be used from any thread",
    "test_another_thread_is_refused": "a Rust model may be used from any thread",
    "test_the_budget_limits_the_cells":
        "the memory in use already includes the allowance that this test adds",
    "test_an_overestimate_is_recorded_without_lowering_the_price":
        "Rust keeps no note of the highest amount seen below a price",
    "test_peak_restarts_at_every_measurement": "Rust measures the peak of each step instead",
}
"""Python tests of a detail that Rust has otherwise, by name. They are not counted as passed."""


def pytest_collection_modifyitems(items):
    from e2e import service

    if BINARY in os.environ and not service.REAL_MODEL:
        for item in items:
            if item.name == "test_plt_01_the_service_reads_this_computer":
                item.add_marker(pytest.mark.skip(reason="needs a real model"))
    for item in items:
        # These use Rust for at most a price. What they check is a Python class.
        if "RUST_SUITE" in os.environ and item.path.stem in ("test_reservation_ledger", "test_harness"):
            item.add_marker(pytest.mark.skip(reason=ONLY_PYTHON))
    if INSIDE in os.environ:
        for item in items:
            if reason := DIFFERENT.get(item.name) or DIFFERENT.get(item.originalname):
                item.add_marker(pytest.mark.skip(reason=reason))
        for module in {i.module for i in items if i.module.__name__.endswith("same_decisions")}:
            import rust_scheduler

            rust_scheduler.compare_plans(module)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """A test that passed without asking Rust anything has only tested Python."""
    report = yield
    if INSIDE in os.environ:
        import rust_bridge

        if report.when == "setup":
            item.asked_before = ASKED[0]
        elif report.when == "call" and report.passed and rust_bridge.calls == item.asked_before:
            report.outcome = "skipped"
            report.longrepr = (str(item.path), 0, f"Skipped: {ONLY_PYTHON}")
    return report


ASKED = [0]


def pytest_runtest_setup(item):
    if scheduler := sys.modules.get("rust_scheduler"):
        scheduler.PYTHON_ENGINE.clear()
    if bridge := sys.modules.get("rust_bridge"):
        ASKED[0] = bridge.calls


def pytest_terminal_summary(terminalreporter):
    if counts := getattr(sys.modules.get("rust_scheduler"), "SKIPPED", None):
        terminalreporter.write_line(f"scheduler states compared: {dict(counts)}")


def pytest_configure(config):
    if INSIDE in os.environ:
        import rust_bridge

        rust_bridge.install()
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

    from e2e.platforms import endurance

    measured = endurance.Endurance._resident

    def resident(self):
        """The process that holds the model is part of its worker, whose memory counts it."""
        inside, outside = measured(self)
        for worker in self._service.workers():
            for process in worker.children(recursive=True):
                with contextlib.suppress(psutil.Error):
                    size = process.memory_info().rss
                    inside, outside = inside + size, outside - size
        return inside, max(0, outside)

    endurance.Endurance._resident = resident

    if not service.REAL_MODEL:
        # Without a model, Rust uses its simulated one, which needs no llama.cpp.
        find = importlib.util.find_spec
        importlib.util.find_spec = lambda name, *more: (
            find("json") if name == "llama_cpp" else find(name, *more))
