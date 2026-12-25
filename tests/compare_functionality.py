"""Run identical reference service tests on Python and Rust in separate processes."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
METRICS = "tests/gateway/metrics/test_metrics_service.py::test_ops_03_every_request_is_counted_once_and_no_secret_appears"


def run_suite(binary, report):
    import pytest

    if binary:
        from e2e import service

        # Only replace the CLI entry point and worker identification. Keep
        # the reference fixtures, per-test environment and assertions intact.
        service.WORKER_NAMES = (f"{binary.name} worker",)

        def spawn(self, *arguments, extra=None):
            self._commands += 1
            log = self.folder / f"{self._commands:02}-{arguments[0]}.log"
            return service.Child([str(binary), *arguments], log, self.environment(extra))

        service.Installation.spawn = spawn

    cases = sorted(str(p) for p in Path("tests/e2e").glob("test_*.py")
                   if p.name != "test_harness.py")
    if not cases:
        raise SystemExit("Missing reference service tests")
    return pytest.main(["-p", "no:cacheprovider", "-q", "--tb=short",
                        f"--junitxml={report}", *cases, METRICS])


def results(report):
    outcomes = {}
    for case in ET.parse(report).iter("testcase"):
        name = case.get("classname", "") + "::" + case.attrib["name"]
        if name in outcomes:
            raise ValueError(f"Duplicate test ID {name}")
        outcomes[name] = next((tag for tag in ("error", "failure", "skipped")
                               if case.find(tag) is not None), "pass")
    return outcomes


def compare(reference, binary):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        str(reference / p) for p in ("tests", "src")))
    runs = []
    ok = True
    with tempfile.TemporaryDirectory() as folder:
        for label in ("Python", "Rust"):
            print(f"Running {label}", flush=True)
            report = Path(folder) / f"{label}.xml"
            command = [sys.executable, "-B", str(Path(__file__).resolve()),
                       str(reference), "--report", str(report)]
            if label == "Rust":
                command.extend(["--binary", str(binary)])
            proc = subprocess.run(command, cwd=reference, env=env)
            ok &= proc.returncode == 0
            runs.append(results(report) if report.exists() else {})

    names = sorted(runs[0].keys() | runs[1].keys())
    print(f"{'Python':10} {'Rust':10} Test")
    passed = 0
    for name in names:
        left, right = (run.get(name, "missing") for run in runs)
        print(f"{left:10} {right:10} {name}")
        passed += left == right == "pass"
    print(f"{passed}/{len(names)} passed on both")
    return 0 if ok and names and passed == len(names) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--binary", type=Path, help="Rust release executable")
    parser.add_argument("--report", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.report:
        sys.exit(run_suite(args.binary, args.report))
    executable = args.binary or ROOT / "target/release" / (
        "memory-aware.exe" if os.name == "nt" else "memory-aware")
    if not executable.is_file():
        parser.error("Build the Rust executable with cargo build --release --locked")
    sys.exit(compare(args.reference.resolve(), executable.resolve()))
