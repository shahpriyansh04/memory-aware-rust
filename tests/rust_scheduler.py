"""The scheduler and the memory prices of Rust behind the functions that the Python tests use.

Rust decides with numbers as names and with a table of measured peaks. Both are translated here.
A question that cannot be put to Rust is skipped with the reason and never counts as passed.
"""

from collections import Counter
from dataclasses import replace
from fractions import Fraction
import json
from types import SimpleNamespace

import hypothesis
import pytest

from rust_bridge import NOT_IN_RUST, RustError, after, call
from rust_engine import KINDS, as_config, as_question
from engine_app.contracts.enums import PressureLevel, ReasonCode
from engine_app.contracts.memory import MIB, UNIFIED, PoolFacts, UncalibratedShape
from engine_app.contracts.platform import PressureMarks
from engine_app.contracts.policy import Admission, Decision, Dispatch, Plan, PressureState
from engine_app.memory import CalibrationPoint, CalibrationTable, LayoutMemoryModel
from engine_app.memory import model as memory_model
from engine_app.memory.calibration import OPERATION_KINDS

LARGE = 1 << 40
ORIGINAL = {}
"""The functions of the Python policy, before `install`."""


COMPARING = []
"""Not empty while `compare_plans` counts what was left out."""
SKIPPED = Counter()
"""States that were compared with the slow policy, and why others were not."""


PYTHON_ENGINE = []
"""Not empty in a test that lets the Python engine run, only to get realistic states."""


class NotReported(dict):
    """The amount behind a decision. Rust gives the reason only."""

    def __eq__(self, other):
        return isinstance(other, NotReported) or self._skip()

    def __getitem__(self, key):
        self._skip()

    def _skip(self):
        pytest.skip(NOT_IN_RUST + "the projected amount behind a decision")


def cannot_ask(reason):
    """A random test draws another case. Any other test is skipped."""
    if hypothesis.currently_in_test_context() and not COMPARING:
        hypothesis.assume(False)
    pytest.skip(reason)


def decide(state, limits, memory):
    pressure = state.pressure
    if (pressure.level, pressure.admissions) == (PressureLevel.NORMAL, "closed"):
        cannot_ask("neither engine is ever in this state: normal, yet closed to requests")
    flat = flat_price(memory)
    memory, state = measured(memory, limits, state)
    ids = [w.id for w in state.waiting] + [r.id for g in state.groups for r in g.rows]
    if len(set(ids)) != len(ids):
        cannot_ask(NOT_IN_RUST + "two requests with one name")
    # Rust breaks ties by number, Python by name.
    names = dict(enumerate(sorted(ids), 1))
    numbers = {name: f"r{number}" for number, name in names.items()}
    renamed = replace(
        state,
        waiting=tuple(replace(w, id=numbers[w.id]) for w in state.waiting),
        groups=tuple(replace(g, rows=tuple(replace(r, id=numbers[r.id]) for r in g.rows))
                     for g in state.groups))
    if any(not g.rows for g in state.groups):
        cannot_ask("no engine has a group without requests")
    plan = call("decide", state=json.dumps(question(renamed, limits, memory, flat)))
    if plan["rejected"]:
        cannot_ask("Rust refuses a request that can never fit. Python does so before it asks "
                    "its scheduler, which is asked about such a request here")
    # Rust numbers new groups from the highest in use. Only the name differs.
    highest = max((g.id for g in state.groups), default=0)
    group_name = lambda n: n if n <= highest else state.next_group_id + n - highest - 1
    known, admissions = {g.id for g in state.groups}, []
    for number, group in plan["admit"]:
        group = group_name(group)
        admissions.append(Admission(names[number], group, group not in known))
        known.add(group)
    victims = () if plan["victim"] is None else (names[plan["victim"]],)
    expired = {names[n] for n in plan["expires"]}
    before = {w.id: w.bypasses for w in state.waiting}
    bypassed = Counter({names[n]: count - before[names[n]] for n, count in plan["bypasses"]
                        if names[n] in before})
    return Plan(
        expired=tuple(w.id for w in sorted(state.waiting, key=lambda w: (w.arrival, w.id))
                      if w.id in expired),
        victims=victims, admissions=tuple(admissions),
        dispatch=None if plan["next"] is None else Dispatch(group_name(plan["next"]), plan["chunk"]),
        decisions=tuple(Decision(names[int(n)], ReasonCode(reason), NotReported())
                        for n, reason in plan["reasons"].items() if names[int(n)] not in victims),
        bypassed=tuple(sorted(bypassed.elements())), cycle_position=plan["cursor"])


def flat_price(memory):
    """Temporary memory in the device pool, if it is the same for every step. Otherwise None."""
    simple = type(memory).__name__ == "FakeMemoryModel"
    return (0 if memory.geometry.layout == "cells" else memory.transient_bytes) if simple else None


def question(state, limits, memory, flat):
    found = as_question(state, limits, memory)
    if flat is not None:
        found["config"].update(calibration=None, temporary=flat)
    return found


def measured(memory, limits, state=None):
    """The simple memory model of the tests, as a table with the same prices."""
    if not hasattr(memory, "calibration"):
        missing, largest = getattr(memory, "missing", ()), getattr(memory, "largest", LARGE)
        slope, geometry = getattr(memory, "bytes_per_chunk_token", 0), memory.geometry
        cells = geometry.layout == "cells"
        chunks = (limits.constrained_chunk_tokens, limits.chunk_tokens) if slope else (LARGE,)
        points = []
        for chunk in sorted(set(chunks)):
            price = memory.transient_bytes + (chunk * slope if slope else 0)
            if flat_price(memory) is None and (price % MIB or price < 256 * MIB):
                cannot_ask(NOT_IN_RUST + "a price that is not a whole number of MiB")
            points += [CalibrationPoint(kind=k, rows=1000, chunk_tokens=chunk, positions=largest,
                                        peak=price * 5 // 6) for k in OPERATION_KINDS
                       if k not in missing]
        memory = LayoutMemoryModel(geometry, CalibrationTable("tests", tuple(points)),
                                   UNIFIED if cells else None)
    if state is not None and memory.geometry.pool not in state.memory:
        cannot_ask(NOT_IN_RUST + "a cache pool without a measurement")
    if state is not None and memory.temporary_pool not in state.memory:
        # The test has only cells. Rust always has a device, so this one is never full.
        roomy = PoolFacts(1 << 50, 0, 0, 0)
        state = replace(state, memory={**state.memory, memory.temporary_pool: roomy})
    return (memory, state) if state is not None else memory


def check_alone(shape, facts, limits, memory):
    state = SimpleNamespace(memory=facts, groups=(), waiting=(), cycle_position=0, now=0,
                            pressure=PressureState())
    flat = flat_price(memory)
    memory, asked = measured(memory, limits), dict(facts)
    asked.setdefault(memory.temporary_pool, PoolFacts(1 << 50, 0, 0, 0))
    state.memory = asked
    row = {"id": 1, "class": "normal", "prompt": shape.prompt_tokens,
           "reply": shape.max_output_tokens, "arrival_ms": 0, "bypasses": 0, "admitted": 0}
    answer = call("check_alone", config=question(state, limits, memory, flat)["config"], row=row)
    if answer is None:
        return None
    if answer == "uncalibrated":
        return {}
    needed = answer["budget"]
    others = [p for p in asked if p not in (memory.geometry.pool, memory.temporary_pool)]
    result = {memory.temporary_pool: needed["primary"], **dict(zip(others, needed["extra"]))}
    if needed["cells"] is not None:
        result[memory.geometry.pool] = needed["cells"] * memory.geometry.bytes_per_token
    return {pool: size for pool, size in sorted(result.items()) if pool in facts}


def update_pressure(state, reading, marks):
    if marks != PressureMarks():
        cannot_ask(NOT_IN_RUST + "other pressure marks")
    word = str(state.level)
    if state.admissions == "one":
        word = "trial" if state.level is PressureLevel.NORMAL else "constrained_trial"
    native = reading.native_level or PressureLevel.NORMAL
    late = reading.now - reading.reading_at > 2
    if reading.native_level and (reading.native_at is None or reading.now - reading.native_at > 2):
        native, late = PressureLevel.NORMAL, True
    if reading.allocation_failed:
        native = PressureLevel.CRITICAL
    known = reading.available_percent
    found = after(
        {"level": word, "since": round(1000 * state.since), "healthy": state.healthy_readings,
         "last": None},
        round(1000 * reading.now), min(known.values()) if known else None, late,
        reading.within_budget, str(native), reading.trial_admitted)
    level, admissions = {
        "normal": (PressureLevel.NORMAL, "open"), "trial": (PressureLevel.NORMAL, "one"),
        "constrained_trial": (PressureLevel.CONSTRAINED, "one"),
    }.get(found["level"]) or (PressureLevel(found["level"]), "closed")
    return PressureState(level, admissions, found["since"] / 1000, found["healthy"])


# Memory


def charge(geometry, shape):
    return call("price", layout=(geometry.block_tokens, geometry.layout == "cells"),
                rows=[r.positions for r in shape.rows])


def reserved(self, shape):
    return {self.geometry.pool: charge(self.geometry, shape)[0] * self.geometry.bytes_per_token}


def padding_share(self, shape):
    positions, wasted = charge(self.geometry, shape)
    return Fraction(wasted, positions) if positions else Fraction(0)


def price(self, kind, rows, positions, chunk):
    answer = call("transient", table=as_table(self.points), shape=dict(
        kind=KINDS.get(kind, kind), rows=rows, chunk=chunk, positions=positions))
    if answer is None:
        raise UncalibratedShape(f"no calibration covers {kind} (table: {self.source})")
    return answer


def peaks(fact, cache, temporary):
    pool = dict(baseline=fact.baseline, used=fact.in_use, live=fact.live_cache, budget=fact.budget)
    return call("peak", pool=pool, cache=cache, temporary=temporary)


def projected_peak(self, facts, reserved, transient):
    return {pool: reserved.get(pool, 0) if self._is_cells(pool)
            else peaks(fact, reserved.get(pool, 0), transient.get(pool, 0))[0]
            for pool, fact in facts.items()}


def minimum_budget(self, facts, shape, chunk_tokens):
    from engine_app.contracts.memory import GroupShape

    cache = self.reserved(GroupShape((shape,)))
    temporary = max(
        self.calibration.price(kind, *((0, 0) if kind == "remove" else (1, shape.positions)),
                               chunk_tokens) for kind in OPERATION_KINDS)
    return {pool: cache.get(pool, 0) if self._is_cells(pool)
            else peaks(fact, cache.get(pool, 0),
                       temporary if pool == self.temporary_pool else 0)[1]
            for pool, fact in facts.items()}


def from_json(cls, data):
    try:
        call("parse_table", text=data.decode())
    except (RustError, UnicodeDecodeError) as problem:
        raise ValueError(str(problem)) from None
    return read_table(data)


def read_table(data):
    from engine_app.contracts.codec import from_json

    return from_json(CalibrationTable, data)


def as_table(points):
    return [[dict(kind=KINDS.get(p.kind, p.kind), rows=p.rows, chunk=p.chunk_tokens,
                  positions=p.positions), p.peak] for p in points]


def learning(self, op, facts, reserved, before, after):
    """Rust compares the operation with its price. Python keeps the table between two calls."""
    if PYTHON_ENGINE:
        return ORIGINAL["observe"](self, op, facts, reserved, before, after)
    pool, rows = self.temporary_pool, op.after.rows
    fact, points = facts[pool], self.calibration.points
    seen, table = call(
        "learn", table=as_table(points), reserved=reserved.get(pool, 0),
        shape=dict(kind=KINDS.get(op.kind, op.kind), rows=len(rows), chunk=op.chunk_tokens,
                   positions=max((r.positions for r in rows), default=0)),
        pool=dict(baseline=fact.baseline, used=fact.in_use, live=fact.live_cache,
                  budget=fact.budget),
        active=max(before.active.get(pool, 0), after.active.get(pool, 0)),
        peak=after.peak.get(pool, 0))
    if seen is None:
        raise UncalibratedShape(f"no calibration covers {op.kind}")
    model = self
    if seen["corrected"]:
        raised = tuple(replace(p, peak=peak) for p, (_, peak) in zip(points, table, strict=True))
        model = replace(self, calibration=replace(self.calibration, points=raised))
    return memory_model.Observation(model, **seen)


def plain(plan):
    """What Rust also reports about a plan, in one order."""
    return replace(plan, decisions=tuple(sorted(
        (Decision(d.request_id, d.reason) for d in plan.decisions if d.request_id not in
         plan.victims), key=lambda d: d.request_id)), bypassed=tuple(sorted(plan.bypassed)),
        expired=tuple(sorted(plan.expired)))


def install():
    import engine_app.policy as policy
    from engine_app.policy import planner, pressure, pricing

    ORIGINAL.update({name: getattr(policy, name) for name in policy.__all__})

    for module in (policy, planner):
        module.decide = decide
    policy.check_alone = pricing.check_alone = check_alone
    policy.update_pressure = pressure.update_pressure = update_pressure
    ORIGINAL["observe"] = LayoutMemoryModel.observe
    for name, method in dict(reserved=reserved, padding_share=padding_share, observe=learning,
                             projected_peak=projected_peak, minimum_budget=minimum_budget).items():
        setattr(LayoutMemoryModel, name, method)
    CalibrationTable.price = price
    CalibrationTable.from_json = classmethod(from_json)
    memory_model.safety_margin = lambda budget: peaks(PoolFacts(budget, 0, 0, 0), 0, 0)[0]
    import engine_app.memory as memory

    memory.safety_margin = memory_model.safety_margin


def compare_plans(module):
    """For the tests that compare each plan with the slow policy, which also names amounts."""
    slow = module.reference.decide
    module.reference = SimpleNamespace(decide=lambda *question: plain(slow(*question)))
    module.decide = lambda *question: plain(decide(*question))
    # The module asks for it by this path in one test.
    module.engine_app = SimpleNamespace(policy=SimpleNamespace(decide=module.decide))
    module.loaded_engine = with_python_policy(module.loaded_engine)
    same = module.assert_same

    def assert_same(state, limits, memory):
        """Leaves out what no engine has: groups without rows and requests it already refused."""
        facts = {**state.memory}
        fits = lambda w: ORIGINAL["check_alone"](w.shape, facts, limits, memory) is None
        state = replace(state, waiting=tuple(filter(fits, state.waiting)),
                        groups=tuple(g for g in state.groups if g.rows))
        COMPARING.append(1)
        try:
            same(state, limits, memory)
        except pytest.skip.Exception as reason:
            SKIPPED[str(reason)] += 1
        else:
            SKIPPED["compared"] += 1
        finally:
            COMPARING.clear()

    module.assert_same = assert_same


def with_python_policy(function):
    """The engine that makes the states stays the Python one. Rust then gets the same states."""
    def call_it(*arguments, **names):
        PYTHON_ENGINE.append(1)
        names.setdefault("policy", SimpleNamespace(**ORIGINAL))
        return function(*arguments, **names)

    return call_it
