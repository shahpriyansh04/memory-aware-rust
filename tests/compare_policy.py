"""Ask the Python and the Rust scheduler what they would do in the same random states.

    uv run --project ../memory-aware python tests/compare_policy.py

A state holds waiting requests, running groups, memory, measured prices and pressure. Every
difference in who starts, who ends, what runs next and what waiting requests are told is counted.
"""

import argparse
from collections import Counter
from random import Random
import sys

from engine_app import policy
from engine_app.contracts.enums import PressureLevel, ServiceClass
from engine_app.contracts.memory import KIB, MIB, CacheGeometry, PoolFacts, RowShape
from engine_app.contracts.policy import (
    ActiveRow, GroupState, PressureState, Snapshot, WaitingRequest,
)
from engine_app.contracts.requests import Limits
from engine_app.memory import CalibrationPoint, CalibrationTable, LayoutMemoryModel
from engine_app.memory.calibration import OPERATION_KINDS

import rust_engine as rust

NOW = 100.0
CONTEXT = 32_768


def some_state(random, kinds=False):
    cells = random.random() < 0.25
    size, block = random.choice((28, 56)) * KIB, 1 if cells else 256
    supply = random.choice((16_384, 32_768)) if cells else None
    limits = Limits(max_active=random.choice((2, 8, 8, 16)), max_groups=random.choice((1, 2, 3, 3, 5)))
    sizes = [(rows, positions) for rows in (1, 4, 16) for positions in (2560, 8192, CONTEXT)]

    def costs():
        """A larger operation never costs less than a smaller one, as in a real measurement."""
        found = {}
        for rows, positions in sizes:
            smaller = [c for (r, p), c in found.items() if r <= rows and p <= positions]
            found[rows, positions] = max(smaller, default=50 * MIB) + random.randrange(150) * MIB
        return found

    shared = costs()
    table = {kind: costs() if kinds else shared for kind in OPERATION_KINDS}
    points = [
        CalibrationPoint(kind, size[0], 256, size[1], table[kind][size])
        for kind in OPERATION_KINDS for size in sizes
    ]
    home = "cells:unified" if cells else "unified"
    memory = LayoutMemoryModel(
        CacheGeometry("cells" if cells else "dense", size, block, home),
        CalibrationTable("random", tuple(points)),
        "unified" if cells else None,
    )

    def shape():
        reply = random.choice((64, 256, 1024))
        prompt = min(round(random.lognormvariate(0, 1) * 1000) + 1, CONTEXT - reply)
        return RowShape(prompt, reply)

    # Arrival, and the order of admission, are independent of each other.
    count = random.randrange(0, limits.max_active + 1)
    groups, ids = [], iter(range(1, 1000))
    admitted = random.sample(range(1000), count)
    while count and len(groups) < limits.max_groups:
        rows = random.randint(1, count)
        first = shape()
        groups.append(GroupState(
            len(groups) + 1, random.choice(tuple(ServiceClass)),
            tuple(ActiveRow(f"{next(ids):05}", RowShape(max(1, first.prompt_tokens - random.randrange(200)),
                  first.max_output_tokens), admitted.pop()) for _ in range(rows)),
            last_dispatch=random.randrange(100), paused=random.random() < 0.1,
        ))
        count -= rows
    waiting = tuple(
        WaitingRequest(f"{(n := next(ids)):05}", "c", random.choice(tuple(ServiceClass)), shape(), n,
                       NOW - 1 if random.random() < 0.05 else NOW + 1e4,
                       random.choice((0, 0, 0, 7, 8)))
        for _ in range(random.randrange(0, 14))
    )
    base = random.choice((1024, 4300)) * MIB + (supply * size if cells else 0)
    held = sum(memory.reserved(g.shape).get(home, 0) for g in groups)
    live = random.randrange(held + 1) if held else 0
    dense = 0 if cells else live
    need = base + (0 if cells else held)
    budget = (need // MIB + random.choice((900, 1500, 3000, 8000))) * MIB
    facts = {"unified": PoolFacts(budget, base, base + dense, dense)}
    if cells:
        facts[home] = PoolFacts(supply * size, 0, live, live)
    idle = {p: PoolFacts(f.budget, f.baseline, f.baseline, 0) for p, f in facts.items()}
    # The engine refuses the others before it asks the policy.
    waiting = tuple(w for w in waiting if policy.check_alone(w.shape, idle, limits, memory) is None)
    level, admissions = random.choice(
        [("normal", "open")] * 6 + [("normal", "one"), ("constrained", "one"), ("constrained", "closed"),
                                     ("critical", "closed"), ("unknown", "closed")])
    cycle = random.randrange(7)
    state = Snapshot(NOW, 1, facts, waiting, tuple(groups),
                     PressureState(PressureLevel(level), admissions), cycle, len(groups) + 1)
    return state, limits, memory


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--states", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--show", type=int, default=1, help="examples to print for each difference")
    parser.add_argument("--kinds", action="store_true",
                        help="give prefill, decode, join, remove and transition costs of their own")
    args = parser.parse_args()
    cases = [some_state(Random(args.seed + i), args.kinds) for i in range(args.states)]
    rust.build()
    answers = rust.ask(rust.as_question(*case) for case in cases)
    differences, same = Counter(), 0
    for number, ((state, limits, memory), (plan, _)) in enumerate(zip(cases, answers, strict=True)):
        ours = rust.comparable_rust(plan, state)
        theirs = rust.comparable(policy.decide(state, limits, memory), state)
        wrong = [k for k in theirs if ours[k] != theirs[k]]
        same += not wrong
        for key in wrong:
            differences[key] += 1
            if differences[key] <= args.show:
                print(f"seed {args.seed + number}, {key}: Python {theirs[key]}, Rust {ours[key]}")
    print(f"{same} of {len(cases)} states got the same decision")
    for key, n in differences.most_common():
        print(f"  {key}: {n} differ")
    return 0 if same == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
