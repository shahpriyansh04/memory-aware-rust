"""The automatic test suite of the Python repository, run against Rust, with a full account.

    uv run --project ../memory-aware --extra mlx --extra llamacpp python tests/suite.py

It takes a few minutes and needs no model and no Mac. Every Python test is in exactly one column:

passed      It ran unchanged and called the Rust code or the Rust service.
failed      It did that and the result was wrong.
different   Rust does this part in another way, or has no such part. The report says why.
elsewhere   It needs another operating system, a GPU, a real model or a tool that is missing here.
Python only It tests a Python class that Rust does not have, so it says nothing about Rust.

Each reason is in bench-results/suite/report.md.
"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import rust_engine as rust
from rust_service import ONLY_PYTHON

OUT = rust.ROOT / "bench-results" / "suite"
COLUMNS = ("passed", "failed", "different", "elsewhere", "Python only")
DIFFERENT = ("Rust ", "neither engine", "a Rust ", "the model of Rust", "the price memory of Rust",
             "the memory in use already")
CALLED = [[path] for path in rust.INSIDE]
"""Folders whose tests call Rust inside the test process. One pytest run each."""
SERVICE = ["tests/e2e"]
"""These start the Rust program. They are slow and run one after the other."""
REST = ("tests/bench", "tests/catalog", "tests/cli", "tests/config", "tests/contracts",
        "tests/engine", "tests/gateway", "tests/packaging", "tests/platforms/common",
        "tests/platforms/fake", "tests/backends/fake", "tests/ui", "tests/worker")
"""Folders that build Python's own gateway, worker, settings and so on, piece by piece."""
AT_ONCE = 3


def pytest(paths, name, *options, **extra):
    environment = {k: v for k, v in os.environ.items() if not k.startswith("ENGINE_")}
    environment |= {"PYTHONPATH": str(rust.ROOT / "tests"), "PYTEST_PLUGINS": "rust_service",
                    "RUST_SUITE": "1"}
    with (OUT / f"{name}.log").open("w", encoding="utf-8") as log:
        code = subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--tb=short", *options,
             *paths], cwd=rust.REFERENCE, env=environment | extra, stdout=log,
            stderr=subprocess.STDOUT, timeout=3600).returncode
    return code


def run(paths):
    """Outcomes of one run as (folder, test, column, reason)."""
    name = paths[0].removeprefix("tests/").replace("/", "-")
    extra = {"RUST_BRIDGE": "1"}
    if paths == SERVICE:
        extra = {"RUST_SERVICE_BINARY": str(rust.SERVICE),
                 "RUST_SERVICE_HOME": str(OUT / "home")}
    report = OUT / f"{name}.xml"
    report.unlink(missing_ok=True)
    code = pytest(paths, name, "-q", f"--junitxml={report}", **extra)
    if code not in (0, 1) or not report.is_file():
        raise SystemExit(f"{paths[0]} could not run. See {OUT / f'{name}.log'}")
    print(f"  {paths[0]}: done", flush=True)
    return [(paths[0], *judge(case)) for case in ET.parse(report).iter("testcase")]


def judge(case):
    test = f"{case.get('classname')}::{case.get('name')}"
    if case.find("failure") is not None or case.find("error") is not None:
        return test, "failed", "see the log"
    skipped = case.find("skipped")
    if skipped is None:
        return test, "passed", ""
    reason = skipped.get("message", "").removeprefix("Skipped: ")
    if reason == ONLY_PYTHON:
        return test, "Python only", reason
    return test, "different" if reason.startswith(DIFFERENT) else "elsewhere", reason


def count(path):
    """Tests in a folder that is not run. Parameters count as in every other number here."""
    name = "count-" + path.removeprefix("tests/").replace("/", "-")
    if not (rust.REFERENCE / path).is_dir():
        return 0
    pytest([path], name, "--collect-only", "-q")
    return len(re.findall(r"^tests/\S+::", (OUT / f"{name}.log").read_text("utf-8"), re.M))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rust.python_for_models()
    print("Building the Rust programs", flush=True)
    rust.build()
    print("Running the Python tests against Rust", flush=True)
    with ThreadPoolExecutor(AT_ONCE) as pool:
        service = pool.submit(run, SERVICE)
        found = [r for part in pool.map(run, CALLED) for r in part] + service.result()
        rest = dict(zip(REST, pool.map(count, REST)))
    table = defaultdict(Counter)
    for folder, _, column, _ in found:
        table[folder][column] += 1
    for folder, number in rest.items():
        table[folder]["Python only"] = number
    lines = [f"| Python tests | {' | '.join(COLUMNS)} |", "|---|" + "---:|" * len(COLUMNS)]
    total = sum(table.values(), Counter())
    for folder, row in [*table.items(), ("**All**", total)]:
        lines.append(f"| {folder} | {' | '.join(str(row[c]) for c in COLUMNS)} |")
    text = [*lines, ""]
    for column in COLUMNS[1:]:
        text += [f"\n## {column.capitalize()}\n"]
        text += [f"- {test}: {reason}" for _, test, c, reason in found if c == column]
        if column == COLUMNS[-1]:
            text += [f"- everything in {folder} ({number})" for folder, number in rest.items()]
    (OUT / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nReasons: {OUT / 'report.md'}")
    return 1 if total["failed"] else 0


if __name__ == "__main__":
    if sys.argv[1:]:
        print(__doc__)
        raise SystemExit(0 if {"-h", "--help"} & {*sys.argv} else 2)
    raise SystemExit(main())
