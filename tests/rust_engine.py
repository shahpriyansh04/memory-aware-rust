"""Puts the Rust engine where the Python benchmarks and final tests expect the Python one.

Everything here runs in an environment that has the Python repository installed. It supplies the
traces, prompts, timing rules and judges. This module only replaces the system under test.
"""

from collections import Counter
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import engine_app
from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.memory import UNIFIED

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(engine_app.__file__).resolve().parents[2]
INSIDE = ("tests/platforms/linux", "tests/platforms/macos", "tests/platforms/windows",
          "tests/backends/mlx", "tests/backends/llamacpp", "tests/policy", "tests/memory")
"""Python tests that can call the Rust code directly, see tests/rust_bridge.py."""
EXE = ".exe" if os.name == "nt" else ""
RELEASE = ROOT / "target" / "release"
SERVICE = RELEASE / f"memory-aware{EXE}"
KINDS = {"finish_prefill": "transition"}
"""Names of operations that differ in the policy's own state."""
SHOWN = 20
"""Lines of the Rust log that go into an error."""


def build():
    """Everything the tests start, from the current source."""
    subprocess.run(["cargo", "build", "--release", "--locked", "--bins", "--examples"],
                   cwd=ROOT, check=True)


def python_for_models():
    """Rust calls MLX-LM and llama.cpp through a Python interpreter. By default it is this one."""
    os.environ.setdefault("MLX_PYTHON", sys.executable)
    os.environ.setdefault("LLAMA_PYTHON", sys.executable)


# The scheduler: one saved state in, one decision out


def as_question(state, limits, memory):
    """What Rust reads for a Python scheduling state. The model's pool comes first."""
    calibration, geometry = memory.calibration, memory.geometry
    cells = geometry.layout == "cells"
    facts = dict(state.memory)
    supply = facts.pop(geometry.pool) if cells else None
    home = facts.pop(memory.temporary_pool)
    late = 10**9

    def row(id, service_class, shape, arrival, bypasses=0, admitted=0, done=0):
        return {"id": int(re.search(r"\d+$", id)[0]), "class": str(service_class),
                "prompt": shape.prompt_tokens, "reply": shape.max_output_tokens,
                "arrival_ms": arrival, "bypasses": bypasses, "admitted": admitted,
                "prompt_done": done}

    pool = lambda f: dict(baseline=f.baseline, used=f.in_use, live=f.live_cache, budget=f.budget)
    return dict(
        config=dict(
            as_config(limits), timeout_ms=[10**8] * 3, budget=home.budget, baseline=home.baseline,
            bytes_per_token=geometry.bytes_per_token, block=geometry.block_tokens,
            cells=supply.budget // geometry.bytes_per_token if cells else None,
            extra_pools=[[pool(f), 0] for f in facts.values()],
            calibration=[[dict(kind=KINDS.get(p.kind, p.kind), rows=p.rows, chunk=p.chunk_tokens,
                               positions=p.positions), p.peak] for p in calibration.points]),
        generation=1, cursor=state.cycle_position,
        pressure=pressure_word(state.pressure),
        used=home.in_use, live=home.live_cache, now_ms=late,
        groups=[dict(id=g.id, last_step=g.last_dispatch, paused=g.paused,
                     rows=[row(r.id, g.service_class, r.shape, 0, admitted=r.admitted, done=r.prompt_done)
                           for r in g.rows]) for g in state.groups],
        waiting=[row(w.id, w.service_class, w.shape,
                     w.arrival if w.expires_at <= state.now else late + w.arrival, w.bypasses)
                 for w in state.waiting],
    )


def pressure_word(pressure):
    if pressure.admissions != "one":
        return str(pressure.level)
    return "trial" if pressure.level is PressureLevel.NORMAL else "constrained_trial"


def as_config(limits):
    return dict(
        max_active=limits.max_active, max_groups=limits.max_groups,
        max_padding_percent=limits.max_padding_percent, comfort_percent=limits.comfort_percent,
        protect_after_bypasses=limits.protect_after_bypasses, max_waiting=limits.queue_requests,
        max_per_client=limits.queue_requests_per_client,
        max_waiting_tokens=limits.queue_prompt_tokens, chunk=limits.chunk_tokens,
        constrained_chunk=limits.constrained_chunk_tokens,
        reserve_tokens=limits.reserve_prompt_tokens + limits.reserve_output_tokens,
        timeout_ms=[round(1000 * limits.queue_timeout_s[c])
                    for c in ("interactive", "normal", "background")])


def ask(questions):
    """Yields each decision and the nanoseconds for it, a status report and a budget check."""
    command = [str(RELEASE / "examples" / f"decide{EXE}")]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as rust:
        for question in questions:
            rust.stdin.write(json.dumps(question) + "\n")
            rust.stdin.flush()
            if not (line := rust.stdout.readline()):
                raise RuntimeError("the Rust scheduler stopped")
            yield json.loads(line)
        rust.stdin.close()


def comparable(plan, state):
    """A Python plan in the terms of a Rust one."""
    number = lambda id: int(re.search(r"\d+$", id)[0])
    left = {w.id for w in state.waiting} - {a.request_id for a in plan.admissions} - set(plan.expired)
    passed = Counter({w.id: w.bypasses for w in state.waiting if w.id in left})
    passed.update(plan.bypassed)
    return {
        "expired": sorted(map(number, plan.expired)),
        "victim": [number(v) for v in plan.victims],
        "admissions": [[number(a.request_id), a.group_id] for a in plan.admissions],
        "next step": [plan.dispatch.group_id, plan.dispatch.chunk_tokens] if plan.dispatch else None,
        "next turn": plan.cycle_position,
        "reasons": {number(d.request_id): str(d.reason) for d in plan.decisions},
        "bypasses": None if stopped(state) else {number(i): n for i, n in passed.items() if n},
    }


def comparable_rust(plan, state):
    victim = [plan["victim"]] if plan["victim"] is not None else []
    return {
        "expired": sorted(plan["expires"]),
        "victim": victim,
        "admissions": plan["admit"],
        "next step": [plan["next"], plan["chunk"]] if plan["next"] is not None else None,
        "next turn": plan["cursor"],
        "reasons": {int(i): r for i, r in plan["reasons"].items() if int(i) not in victim},
        "bypasses": None if stopped(state) else dict(plan["bypasses"]),
    }


def stopped(state):
    return state.pressure.level in (PressureLevel.CRITICAL, PressureLevel.UNKNOWN)


def measure_decisions(decisions, first_states, active=None, waiting=None, say=lambda text: None):
    """As bench.load.decisions.measure: the same engines, loads and states, timed in Rust.

    The Python engine keeps the load going. Each state it asks its policy about goes to Rust too.
    """
    from bench.load import decisions as python
    from bench.load.states import loaded_engine
    import engine_app.policy as policy

    active, waiting = active or python.ACTIVE, waiting or python.WAITING
    seen = []

    def decide(state, limits, memory):
        plan = policy.decide(state, limits, memory)
        seen.append((state, limits, memory, plan))
        return plan

    watching = SimpleNamespace(**{**vars(policy), "decide": decide})

    times = {name: [] for name in ("decisions", "first", "status", "budget")}
    engines = different = 0

    def as_one(kind):
        """Every plan of one decision. Their times are added up."""
        times[kind].append(0.0)
        for question in seen:
            yield kind, question

    def states():
        nonlocal engines
        while len(times["decisions"]) < decisions:
            loaded = loaded_engine(engines, active + python.SPARE, waiting + python.SPARE,
                                   watching, calm=True)
            for _ in range(python.STEPS):
                running, waits = loaded.counts()
                if running < active or waits < waiting:
                    break
                seen.clear()
                loaded.tick()
                # A plan can be made again after buffers are released. All of them take time.
                yield from as_one("decisions")
            engines += 1
            say(f"{len(times['decisions'])} decisions of {engines} engines")
        for seed in range(first_states):
            loaded = loaded_engine(python.FIRST_SEED + seed, active, waiting, watching)
            seen.clear()
            loaded.engine._decide(())
            yield from as_one("first")

    kept = []

    def questions():
        for kind, (state, limits, memory, plan) in states():
            kept.append((kind, state, plan))
            yield as_question(state, limits, memory)

    for answer, (took, status, budget) in ask(questions()):
        kind, state, plan = kept.pop()
        times[kind][-1] += took / 1e9
        times["status"].append(status / 1e9)
        times["budget"].append(budget / 1e9)
        ours, theirs = comparable_rust(answer, state), comparable(plan, state)
        # Python never uses the number of a group again, Rust takes the next free one.
        for one in (ours, theirs):
            old = {g.id for g in state.groups}
            new = {}
            name = lambda id: id if id in old else new.setdefault(id, f"new {len(new)}")
            one["admissions"] = [[r, name(g)] for r, g in one["admissions"]]
            if one["next step"]:
                one["next step"][0] = name(one["next step"][0])
        different += ours != theirs
    if different:
        raise RustError(f"{different} decisions differ from those of Python")
    return python.Result(active, waiting, engines, *(python.times(times[k]) for k in times))


# The model: replay, calibration and fixed replies


def model_job(job, spec, **more):
    """Run one job of examples/bench_run.rs in a process of its own."""
    model = {"alias": spec.alias, "backend": spec.backend, "path": str(spec.model_path),
             "revision": spec.revision}
    command = [str(RELEASE / "examples" / f"bench_run{EXE}")]
    with tempfile.TemporaryFile("w+") as log:
        done = subprocess.run(command, input=json.dumps({"job": job, "model": model, **more}),
                              stdout=subprocess.PIPE, stderr=log, text=True)
        log.seek(0)
        text = log.read()
    if done.returncode != 0:
        raise RustError("\n".join(text.splitlines()[-SHOWN:]))
    return json.loads(done.stdout.splitlines()[-1])


class RustError(RuntimeError):
    pass


def tokenizer_of(path):
    """The tokenizer of the Python engine, without its weights."""
    from mlx_lm import utils

    from engine_app.backends.mlx.tokenizer import MlxTokenizer

    return MlxTokenizer(utils.load_tokenizer(path))


def budget_of(spec):
    """The same budget as the Python engine gets."""
    from bench.targets import budgets, create_backend

    backend, _ = create_backend(spec)
    return budgets(spec, backend)[UNIFIED]


def replay_here(spec, trace, run):
    """One replay by the Rust engine, or by its plain queue. Call it in a process of its own."""
    from bench.calibration import describe
    from bench.metrics import RunResult
    from bench.target import (
        LayoutSample, MemorySample, Recorder, build_prompt, digest_prompts)
    from bench.timing import RealClock

    records = Recorder(trace, RealClock()).records
    try:
        render = tokenizer_of(spec.model_path).render
        prompts = {r.id: build_prompt(r, render) for r in trace.requests}
        numbers = {r.id: i for i, r in enumerate(trace.requests)}
        found = model_job(
            "replay", spec, budget=budget_of(spec), fifo=spec.target == "fifo",
            config=as_config(spec.limits), table=json.loads(spec.calibration.to_json()),
            requests=[{"class": str(r.service_class), "client": r.client, "prompt": prompts[r.id],
                       "reply": r.max_output_tokens, "at_s": r.at_s} for r in trace.requests],
            events=[{"at_s": e.at_s, "cancel": numbers[e.request] if e.kind == "cancel" else None,
                     "pressure": str(e.level) if e.kind == "pressure" else None}
                    for e in trace.events])
    except Exception as problem:
        print(problem, file=sys.stderr)
        return RunResult(spec.target, run, False, records, error=type(problem).__name__)
    results = []
    for record, seen in zip(records, found["records"], strict=True):
        ending = seen.pop("ending")
        results.append(replace(record, **seen, outcome=outcome(ending), reason=ending or ""))
    settings = {**found["settings"], **describe(spec.calibration)}
    settings[f"budget_bytes.{UNIFIED}"] = settings.pop("budget_bytes")
    return RunResult(
        spec.target, run, False, tuple(results),
        tuple(MemorySample(at, {UNIFIED: active}, {UNIFIED: reusable}, {UNIFIED: peak})
              for at, active, reusable, peak in found["memory"]),
        tuple(LayoutSample(*sample) for sample in found["layout"]),
        found["allocation_failures"], digest_prompts(prompts), settings)


def outcome(ending):
    if ending is None:
        return "missing"
    if ending in ("length", "stop"):
        return "finished"
    kind = ending.partition("_")[0]
    return kind if kind in ("failed", "canceled", "expired") else "rejected"


def run_in_process(python):
    """The runner's own function, with the Rust engine as `engine` and `fifo`. MLX-LM stays."""
    from bench import runner
    from bench.metrics import RunResult
    from bench.targets import PRICED

    def run(spec, trace, number):
        if spec.target not in PRICED:
            return python(spec, trace, number)
        try:
            return runner.in_child(replay_here, spec, trace, number)
        except BrokenProcessPool:
            from bench.target import Recorder
            from bench.timing import RealClock

            records = Recorder(trace, RealClock()).records
            return RunResult(spec.target, number, False, records, error="process died")

    return run


def calibrate_here(spec, trace, file=None):
    """What this trace needs, measured on the Rust engine. The file format is the same."""
    from bench.calibration import sizes
    from bench.targets import SetupError
    from engine_app.contracts.backend import ModelInfo
    from engine_app.contracts.memory import CacheGeometry
    from engine_app.memory import CalibrationTable

    budget = budget_of(spec)
    try:
        facts = model_job("facts", spec, budget=budget)
        info = ModelInfo(spec.alias, facts["context"], CacheGeometry(
            "dense", facts["bytes_per_token"], facts["block"], UNIFIED))
        shapes = []
        for size in sizes(trace, spec.limits, info, 32):
            rows = 1
            while rows < size.most_rows:
                shapes.append((size.positions, rows))
                rows *= 2
            shapes.append((size.positions, size.most_rows))
        with tempfile.TemporaryDirectory() as folder:
            target = Path(file).resolve() if file else Path(folder) / "calibration.json"
            model_job("calibrate", spec, budget=budget, chunk=spec.limits.chunk_tokens,
                      shapes=shapes, file=str(target))
            return CalibrationTable.from_json(target.read_bytes())
    except (RustError, OSError, ValueError) as problem:
        raise SetupError(f"the Rust engine could not measure its memory: {problem}") from problem


def compare_replies(model, prompts, reply):
    """As bench.final.correctness.compare, with the replies of the Rust engine."""
    from bench.final import correctness as python
    from bench.targets import Spec
    from engine_app.contracts.requests import ChatMessage

    spec = Spec("engine", model.backend, model.path, model.alias, model.revision)
    tokenizer = tokenizer_of(model.path)
    tokens = [tuple(tokenizer.render([ChatMessage("user", text)])) for text in prompts]
    ends = tokenizer.end_token_ids
    found = model_job("replies", spec, budget=budget_of(spec), prompts=tokens, reply=reply,
                      chunk=python.CHUNK)
    reference = python.Reference(model.path)
    differences = []
    for number, prompt in enumerate(tokens):
        single = found["alone"][str(number)]
        others = {"in a group": found["together"][str(number)],
                  "with MLX-LM": reference.reply(prompt, reply, ends)}
        for where, other in others.items():
            same = python.first_difference(single, other)
            if same is not None:
                gap = reference.gap(prompt, single, other, same)
                differences.append(python.Difference(number, where, same, gap))
    return differences


# Rust's own tests, where the final tests run the unit tests of the Python code


def cargo_tests(folder, timeout_s=3600.0):
    """`cargo test`, in the form that the final tests expect from pytest."""
    from bench.final.tests import Record, TestRun, _problem

    folder.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("ENGINE_")}
    command = ["cargo", "test", "--release", "--locked", "--no-fail-fast", "--"]
    if has_mlx():
        command += ["--include-ignored", "--skip", "local_gguf"]
        env["MLX_MODEL"] = str(ROOT / "tests" / "fixtures" / "tiny")
    log = folder / "cargo.log"
    with log.open("w", encoding="utf-8") as file:
        try:
            code = subprocess.run(command, cwd=ROOT, env=env, stdout=file, stderr=file,
                                  timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            code = None
    words = {"ok": "passed", "FAILED": "failed", "ignored": "skipped"}
    records = [
        Record(name, words[word], 0.0, "" if word == "ok" else why.strip(", ") or "see cargo.log",
               "", {})
        for name, word, why in re.findall(r"^test (\S+)(?: - should panic)? \.\.\. "
                                          r"(ok|FAILED|ignored)(.*)$", log.read_text("utf-8"), re.M)
    ]
    return TestRun(tuple(records), _problem(code, records, timeout_s))


def has_mlx():
    done = subprocess.run([os.environ["MLX_PYTHON"], "-I", "-c", "import mlx.core, mlx_lm"],
                          capture_output=True)
    return done.returncode == 0


# Which program a result belongs to

PROGRAM = ("src", "Cargo.toml", "Cargo.lock", "examples", "build.rs", "tests/final.py", "tests/rust_engine.py",
           "tests/rust_service.py", "tests/rust_bridge.py", "tests/rust_scheduler.py")
REFERENCE_PROGRAM = ("src", "bench/targets", "bench/final", "bench/load", "tests/e2e", "tests/conformance", *INSIDE, *(
    f"bench/{name}.py" for name in ("builtin", "gate", "metrics", "runner", "target", "timing",
                                    "trace")))


def git(root, *arguments):
    done = subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


def code_version(python):
    """The Rust commit. It is "-dirty" if tracked files of either repository were changed."""

    def version(root=ROOT):
        commit = python(ROOT)
        dirty = python(REFERENCE).endswith("-dirty") and not commit.endswith("-dirty")
        return f"{commit}-dirty" if dirty else commit

    return version


def same_program(a, b):
    """Whether two Rust commits hold the same engine. Other files may differ."""
    if a == b:
        return True
    if not all(re.fullmatch(r"[0-9a-f]{40}", commit) for commit in (a, b)):
        return False
    done = subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", a, b, "--", *PROGRAM],
                          capture_output=True)
    return done.returncode == 0


def reference_version():
    """Changes only if the Python tests, traces, judges or MLX-LM control change."""
    trees = [git(REFERENCE, "rev-parse", f"HEAD:{path}") for path in REFERENCE_PROGRAM]
    return hashlib.sha256("\n".join(trees).encode()).hexdigest()[:16]
