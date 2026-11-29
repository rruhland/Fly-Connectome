"""Separate early and late conditional returns from the causal effect of enabling learning."""

from collections import Counter
from pathlib import Path

import numpy as np

from . import tt143_carry_the_teacher as trial
from . import tt147_learning_timescale as paired
from . import tt151_motor_consolidation as motor
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import validate
from .tt150_paid_center import category, project

ROOT = Path("artifacts/tt165_rally_age")
SOURCES = {
    "boundary_frozen": paired.OUT,
    "same_start_active": trial.ROOT / "assessment.json.gz",
    "fresh_ordinary": trial.ROOT / "teacher.json.gz",
    "fresh_selective": motor.ROOT / "surprise.json.gz",
}
CUTS = (0, 1, 5, 15, 30, 50, 100)


def offers(row):
    delivered = [d for d in row["placements"]["delivered"] if d.get("near_bounce")]
    hits = [bool(d.get("near_landed")) for d in delivered]
    if sum(hits) != row["score"]["learner"] or not all(hits[:-1]):
        raise ValueError("Received score or terminal delivery mismatch")
    for i, (d, paid) in enumerate(zip(delivered, hits, strict=True)):
        line = d.get("receive_line")
        group = category(*project(line)[:2]) if line else "unmeasured"
        yield i, group, paid


def per_game(row):
    buckets = [Counter() for _ in CUTS]
    for i, group, paid in offers(row):
        bucket = buckets[int(np.searchsorted(CUTS, i, side="right")) - 1]
        bucket["offers"] += 1
        bucket["paid"] += paid
        bucket[group + "_offers"] += 1
        bucket[group + "_paid"] += paid
    return buckets


def summarize(rows):
    vals = [per_game(r) for r in rows]
    total = [sum((g[j] for g in vals), Counter()) for j in range(len(CUTS))]
    return dict(
        sources=len(vals),
        own=sum(r["score"]["learner"] for r in rows),
        opponent=sum(r["score"]["opponent"] for r in rows),
        after_prior_returns={str(j): v for j, v in zip(CUTS, total, strict=True)},
    )


def effects(u, v):
    if len(u["rows"]) != len(v["rows"]) or u["cards"] != v["cards"]:
        raise ValueError("Different assigned releases")
    counts = [[r["score"]["learner"] for r in s["rows"]] for s in (u, v)]
    arr = np.array(counts)
    deltas = {}
    for left, right in zip(CUTS, (*CUTS[1:], 10000), strict=True):
        d = np.diff(np.clip(arr - left, 0, right - left), axis=0)[0]
        deltas[str(left)] = dict(
            own_delta=int(d.sum()),
            better=int((d > 0).sum()),
            worse=int((d < 0).sum()),
            tied=int((d == 0).sum()),
        )
    if sum(v["own_delta"] for v in deltas.values()) != int(np.diff(arr, axis=0).sum()):
        raise ValueError("Decomposition does not recover paired effect")
    return deltas


def main():
    docs = {k: _read(p) for k, p in SOURCES.items()}
    for d in docs.values():
        for c, r in zip(d["cards"], d["rows"], strict=True):
            validate(c, r)
    frozen, live = docs["boundary_frozen"], docs["same_start_active"]
    if any(
        a["memory"]["before"] != b["memory"]["before"]
        for a, b in zip(frozen["rows"], live["rows"], strict=True)
    ):
        raise ValueError("Nonmatching point boundaries")
    result = dict(
        sources={k: _hash(p) for k, p in SOURCES.items()},
        starts=CUTS,
        groups={k: summarize(d["rows"]) for k, d in docs.items()},
        immediate_effect_by_stage=effects(frozen, live),
        selective_vs_unrestricted_learning=effects(
            docs["fresh_ordinary"], docs["fresh_selective"]
        ),
        interpretation="Conditional success given arrival at each rally age mixes learning and survival; stage contributions instead count actual added or lost legal returns over all assigned games, including zeroes. TT147's 24 pairs restore exactly the same achieved motor state separately at each game start; TT151's 48 pairs share only the original starting state and can grow apart across games. Surface classes are evaluator-only projected x and z at the same y=-1.53 m (TT150).",
    )
    ROOT.mkdir(exist_ok=True)
    _write(ROOT / "results.json", result)


if __name__ == "__main__":
    main()
