"""Isolate motor knowledge earned in real short points, with an equally sized long-game control."""

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import tt111_continual_retention as trial
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import identical, load_rows
from .tt54_training_speedups import enabled
from .tt116_validate_memory import read_bank

ROOT = Path("artifacts/tt119_short_experience")
PLAN = ROOT / "protocol.json"
course, season = trial.course, trial.season


def bank_model(bank, serial):
    memory = course.mpc.Fragments.__new__(course.mpc.Fragments)
    memory.online = deque(bank, maxlen=768)
    return SimpleNamespace(priors=memory, serial=serial)


def reconstruct():
    original = load_rows(trial.prior.CARRY)
    path = trial.prior.CARRY.with_suffix("").with_suffix(".npz")
    with np.load(path) as f:
        serial = int(f["serial"])
    d = _read(trial.LAST)
    previous = bank_model(original, serial)
    history = {}
    for i in range(0, 96, 12):
        path = trial.prior.ROOT / (
            "live.npz" if i + 12 == 96 else f"live-{i + 12:02}.npz"
        )
        with np.load(path) as weights:
            final = read_bank(weights)
            if int(weights["serial"]) != serial + i + 12:
                raise ValueError("Snapshot belongs to a different point")
        games = d["rows"][i : i + 12]
        counts = [r["planner"].get("credited_fragments", 0) for r in games]
        n = sum(counts)
        if not 0 < n < len(final):
            raise ValueError("Incomplete overlap")
        if not all(
            identical(a, b)
            for a, b in zip(
                list(previous.priors.online)[-(len(final) - n) :],
                final[:-n],
                strict=True,
            )
        ):
            raise ValueError("Broken overlap between actual practice checkpoints")
        cursor = len(final) - n
        for j, (row, size) in enumerate(zip(games, counts, strict=True), i + 1):
            if previous.priors.digest() != row["memory"]["before"]:
                raise ValueError("Different memory before rally")
            earned = final[cursor : cursor + size]
            for state, goal, tag in earned:
                if tag[:2] != ("live", serial + j):
                    raise ValueError("Experience from another point")
                history.setdefault(tag, []).append((state, goal, tag))
            previous.priors.online.extend(earned)
            if previous.priors.digest() != row["memory"]["after"]:
                raise ValueError("Different earned movements")
            cursor += size
    return original, history, serial, [r["score"]["learner"] for r in d["rows"]]


def match(history, serial, scores):
    buckets = defaultdict(lambda: ([], []))
    for tag, group in history.items():
        idx = tag[1] - serial - 1
        buckets[len(group)][int(scores[idx] > 4)].append(tag)
    rng = np.random.default_rng(11911059)
    selected = {"short": [], "long": []}
    for short, long in buckets.values():
        if not short or not long:
            continue
        steps = np.abs(np.subtract.outer([t[1] for t in short], [t[1] for t in long]))
        # Minimize total separation in practice time, using random tie breaks.
        rows, cols = linear_sum_assignment(
            steps + rng.random(steps.shape) / (len(short) + 1)
        )
        selected["short"].extend(short[j] for j in rows)
        selected["long"].extend(long[j] for j in cols)
    return {k: sorted(v) for k, v in selected.items()}


def make(feeds):
    original, history, serial, scores = reconstruct()
    pairs = match(history, serial, scores)
    fresh = _read(trial.PLAN)
    used = set(fresh["exclude"]) | {c["id"] for c in fresh["practice"]}
    candidates = [
        s["id"]
        for s in trial.opening_candidates(course.mpc.measured_launches(feeds))
        if s["id"] not in used
    ]
    rng = np.random.default_rng(11955791)
    held = [
        dict(
            trial.card(int(v), "full", k, int(rng.integers(1, 2**30))),
            profile="reach",
            opening="random",
            reply_seed=int(rng.integers(1, 2**30)),
        )
        for k, v in enumerate(rng.choice(sorted(candidates), 24, replace=False))
    ]
    design = dict(
        practice=fresh["practice"][:24],
        assessment=held,
        prior=_hash(trial.prior.CARRY),
        course=_hash(trial.LAST),
        scores=scores,
        sources={},
    )
    ROOT.mkdir(exist_ok=True)
    for name, tags in pairs.items():
        learned = [r for tag in tags for r in history[tag]]
        model = bank_model(original + learned, serial + len(scores))
        file = ROOT / f"{name}-bank.npz"
        checksum = course.save(model, file)
        design["sources"][name] = dict(tags=tags, learned=len(learned), bank=checksum)
        _write(
            ROOT / f"{name}-bank.json",
            dict(
                cards=_read(trial.prior.PLAN)["practice"],
                rows=[None] * (len(scores) - 1)
                + [dict(memory=dict(after=model.priors.digest()))],
                checkpoint_sha256=checksum,
                serial=model.serial,
                course=design["course"],
            ),
        )
    design["rule"] = (
        "Recover actually earned whole movements from the same chronological 96-game source. Only use movements earned in natural points ending at four own returns or fewer for the short arm. The long control has the same number of scored actions with exactly the same fragment counts and is matched by practice time. Both memories are added to the same old motor bank; each has the same capacity. Freeze them and play all 24 TT111 openings. Test generalization on 24 previously unused release IDs if either short versus pre-practice or short versus long improves by at least 12 total and on more releases than it shortens. All physical games and zeroes count. This isolates the recorded experience; the original source learned during long points as well."
    )
    # Normalize tuple tags to their on-disk representation for a repeated build.
    if PLAN.exists() and _read(PLAN) != json.loads(json.dumps(design)):
        raise ValueError("Changed practice assignment")
    _write(PLAN, design)


def run(a):
    design = _read(PLAN)
    if a.condition in ("short", "long"):
        source = ROOT / f"{a.condition}-bank.json"
        if _hash(source.with_suffix(".npz")) != design["sources"][a.condition]["bank"]:
            raise ValueError("Different achieved movements in starting archive")
    else:
        source = trial.prior.CARRY
    evaluate(a, source, PLAN, ROOT / f"{a.deck}-{a.condition}.json.gz")


def evaluate(a, source, plan, output):
    with np.load(source.with_suffix("").with_suffix(".npz")) as f:
        parent_serial = int(f["serial"])
    a.carry = source
    ordinary = course.resume

    def restore(model, path, doc):
        if path == source.with_suffix("").with_suffix(".npz"):
            doc = dict(
                doc, rows=[None] * (parent_serial - len(doc["rows"])) + doc["rows"]
            )
        return ordinary(model, path, doc)

    rank = season.fresh.shot.Coverage(_read(season.fresh.RISK))
    a.out = output
    with (
        enabled(),
        patch.object(course, "PLAN", plan),
        patch.object(course, "resume", restore),
        patch.object(
            course.mpc, "MPC", lambda *v, **kw: season.Player(*v, coverage=rank, **kw)
        ),
    ):
        course.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("condition", choices=("plan", "short", "long", "original"))
    p.add_argument("--deck", choices=("practice", "assessment"), default="practice")
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.add_argument("--resume", action="store_true")
    p.set_defaults(n=24, mode="frozen", cap=240)
    a = p.parse_args()
    make(a.feeds) if a.condition == "plan" else run(a)
