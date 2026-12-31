"""The final tests of the Python repository, run against the Rust engine and service.

Without a name, this shows all of them and starts nothing:

    uv run --project ../memory-aware --extra mlx python tests/final.py

    uv run --project ../memory-aware --extra mlx python tests/final.py g1_uniform

Names, options, traces, limits and judges are those of `python -m bench.final`. Only the system
under test is another one. Results are in bench-results/final of this repository.
"""

import contextlib
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import shutil
import sys

import rust_engine as rust

COMMAND = "uv run --project ../memory-aware --extra mlx python tests/final.py"
TINY = "--tiny"
OUT = rust.ROOT / "bench-results" / "final"


def main(arguments):
    sys.path[:0] = [str(rust.REFERENCE)]
    if not (rust.REFERENCE / "bench" / "final" / "__main__.py").is_file():
        print("Start this with the Python repository as the project, as shown in --help.",
              file=sys.stderr)
        return 2
    from bench.final import __main__ as runner

    if "-h" in arguments or "--help" in arguments:
        print(f"{__doc__}\nAlso {TINY}: try everything in minutes with a tiny random model, also "
              "without a Mac. It proves nothing.\n")
        return runner.main(["--help"])
    tiny = TINY in arguments
    arguments = [a for a in arguments if a != TINY]
    rust.python_for_models()
    connect(runner, tiny)
    if tiny:
        arguments.append("--quick")
    if any(name in arguments for name in runner.part_names()):
        print("Building the Rust programs", flush=True)
        rust.build()
        return runner.main(arguments)
    shown = io.StringIO()
    with contextlib.redirect_stdout(shown):
        code = runner.main(arguments)
    print(shown.getvalue().replace("uv run python -m bench.final", COMMAND), end="")
    return code


def connect(runner, tiny):
    """Replace the Python engine and service in every part. Nothing else is changed."""
    from bench import environment, runner as benchmark
    from bench.final import (
        correctness, g2_service, g3_platforms, g4_decisions, g4_endurance, memory, part, pressure,
        requirements, units)

    benchmark.run_in_process = rust.run_in_process(benchmark.run_in_process)
    benchmark.calibrate_here = rust.calibrate_here
    correctness.compare = rust.compare_replies
    g4_decisions.measure = rust.measure_decisions

    # Tests of the service start the Rust program. Tests of Python code are replaced by Rust's own.
    python_tests = memory.run_tests
    os.environ["PYTEST_PLUGINS"] = "rust_service"
    os.environ["PYTHONPATH"] = str(rust.ROOT / "tests")
    os.environ["RUST_SERVICE_BINARY"] = str(rust.SERVICE)
    os.environ["RUST_SERVICE_HOME"] = str(rust.ROOT / "bench-results" / "e2e-home")

    def run_tests(folder, tests, *more, **options):
        if any(test.startswith("tests/e2e") for test in tests):
            return python_tests(folder, tests, *more, **options)
        return rust.cargo_tests(folder)

    for module in (correctness, g2_service, g3_platforms, g4_endurance, memory, pressure, units):
        module.run_tests = run_tests
    g3_platforms.plan = plan(g3_platforms, g3_platforms.plan)

    version = rust.code_version(environment.code_version)
    for module in (environment, benchmark, requirements, g3_platforms, g4_decisions, g4_endurance):
        module.code_version = version
    part.same_program = rust.same_program
    settings = runner.load_settings
    runner.load_settings = lambda: replace(
        found := settings(),
        text=f"{found.text}\n# Rust engine. Python tests: {rust.reference_version()}\n")
    runner.OUT = OUT / "tiny" if tiny else OUT
    if tiny:
        use_tiny_model(OUT / "tiny" / "model")


def plan(g3, python):
    """The checks of gate G3 that say something about the Rust program."""

    def policy():
        text = (rust.ROOT / "src" / "policy.rs").read_text("utf-8")
        if g3._OS_NAMES.search(text) or "target_os" in text:
            return g3.Check("", "failed", "The policy names an operating system.")
        return g3.Check("", "passed", "The policy names no operating system.")

    def checks(system, folder, quick):
        service = [c for c in python(system, folder, quick) if c[0] == "demonstration"]
        own = lambda: g3.suite("", rust.cargo_tests(folder / "rust_tests"))
        return [("policy", True, policy), ("rust_tests", True, own), *service]

    return checks


def use_tiny_model(folder):
    """The random model of tests/fixtures, with room for the long prompts of the traces."""
    from bench.final import (
        correctness, g2_service, g4_service, memory, pressure, real, requirements, speed)
    from bench.runner import model_revision
    from bench.targets import Spec
    from engine_app.contracts.requests import ModelRef

    shutil.copytree(rust.ROOT / "tests" / "fixtures" / "tiny", folder, dirs_exist_ok=True)
    config = json.loads((folder / "config.json").read_text())
    config["max_position_embeddings"] = 32_768
    (folder / "config.json").write_text(json.dumps(config))
    revision = model_revision(folder)
    for module in (real, speed, pressure):
        module.spec = lambda: Spec("", "mlx", folder, "tiny", revision)
    for module in (real, correctness):
        module.installed_model = lambda: ModelRef("tiny", "mlx", folder, revision)
    for module in (real, g4_service):
        module.installed_models = lambda: []
    # Without a name, the service tests use the simulated model.
    memory.SERVICE_TESTS = g2_service.SERVICE_TESTS = {}
    requirements.ON_THE_MAC = frozenset()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
