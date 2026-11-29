"""Use fast within-rally learning and carry forward whole successful replies to past mistakes."""

import argparse
from collections import deque
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt107_resume_interception as origin
from .tt4_transfer_trial import _hash, _read, _write
from .tt54_training_speedups import enabled

ROOT = Path("artifacts/tt110_retain_repairs")
PLAN = ROOT / "course.json"
BOUNDARY = ROOT / "shared.json"
FIRST = origin.ROOT / "after-first.json.gz"
course, season = origin.course, origin.season
# Scales in m and m/s for comparing two observed incoming arcs.
SCALE = np.array([0.075, 0.034, 0.33, 0.45, 0.43])


def crossing(notes):
    """Interpolate between two past camera sightings at the same depth."""
    for a, b in zip(reversed(notes[:-1]), reversed(notes[1:])):
        p, q = np.asarray(a["p"]), np.asarray(b["p"])
        ticks = b["tick"] - a["tick"]
        if 0 < ticks <= 8 and p[1] >= -1.10 >= q[1] and p[1] - q[1] > 0.025:
            f = (-1.10 - p[1]) / (q[1] - p[1])
            pos = p + f * (q - p)
            return np.r_[pos[[0, 2]], (q - p) * 60 / ticks]
    return None


def contexts(row):
    # Only past RGB search observations, the two sides' public paid-return
    # pulses and point termination enter memory selection. The opening toss
    # is excluded by the same own-return count as the ordinary learner.
    pulses = [e for e in row["events"] if e["kind"] == "legal_return"]
    own = [e["step"] - 1 for e in pulses if e["side"] == 1]
    n = row["score"]["learner"]
    marks = own[-n:] if n else []
    prev = -1
    paid = {}
    for k, t in enumerate(marks, 1):
        ctx = crossing([s for s in row["searches"] if prev < s["tick"] <= t])
        if ctx is not None:
            paid[k] = ctx
        prev = t
    missed = None
    if row["events"][-1]["kind"] == "point" and pulses and pulses[-1]["side"] == -1:
        missed = crossing([s for s in row["searches"] if s["tick"] > prev])
    return paid, missed


def distance(a, b):
    return np.linalg.norm((a - b) / SCALE, axis=-1) / np.sqrt(len(SCALE))


def select(paid, errors):
    if not errors:
        return []
    d = {k: float(distance(x, np.array(errors)).min()) for k, x in paid.items()}
    choices = []
    for k in sorted(d, key=d.get):
        if d[k] > 1.10:
            break
        if all(distance(paid[k], paid[j]) > 0.60 for j in choices):
            choices.append(k)
            if len(choices) == 2:
                break
    return choices


def plan():
    initial = _read(origin.CARRY)
    first = _read(FIRST)
    full = _read(origin.PLAN)
    r = first["rows"][0]
    before = initial["rows"][-1]["memory"]["after"]
    if (
        len(first["rows"]) != 1
        or first["cards"][0] != full["practice"][0]
        or before != r["memory"]["before"]
        or _hash(origin.CARRY) != full["carry"]
    ):
        raise ValueError("Shared starting weights or first played point changed")
    ROOT.mkdir(exist_ok=True)
    npz = origin.CARRY.with_suffix("").with_suffix(".npz")
    with np.load(npz) as f:
        serial = int(f["serial"])
        np.savez_compressed(
            BOUNDARY.with_suffix(".npz"),
            states=f["states"],
            goals=f["goals"],
            tags=f["tags"],
            serial=serial + 1,
        )
    _, missed = contexts(r)
    _write(
        BOUNDARY,
        dict(
            parent_serial=serial,
            rows=[dict(memory=dict(after=before))],
            cards=first["cards"][:1],
            checkpoint_sha256=_hash(BOUNDARY.with_suffix(".npz")),
            source=_hash(npz),
            shared_experience=_hash(FIRST),
            first_terminal_optical_context=None if missed is None else missed.tolist(),
        ),
    )
    _write(
        PLAN,
        dict(
            practice=full["practice"][1:24],
            origin=_hash(origin.PLAN),
            boundary=_hash(BOUNDARY),
            exposure="The first point was played once by the common fast learner and used to develop the hypothesis. It is excluded from comparison. Both variants keep its observed terminal mistake and start the next point with the same older motor bank. Across the next 23 full games, both learn normally inside every rally. Only the repair learner retains scored joint segments from balls resembling earlier optically observed mistakes. The matched episodic control clears its fast updates between games. All actual incoming shots count.",
        ),
    )


def run(args):
    design = _read(PLAN)
    boundary = _read(BOUNDARY)
    if design["boundary"] != _hash(BOUNDARY) or design["origin"] != _hash(origin.PLAN):
        raise ValueError("Changed assessment")
    errors = deque(maxlen=96)
    first = boundary["first_terminal_optical_context"]
    if first is not None:
        errors.append(first)
    if args.resume:
        for r in _read(args.out)["rows"]:
            if r["retention"]["miss"] is not None:
                errors.append(r["retention"]["miss"])
    ordinary = course.mpc.play
    restore = course.resume

    def checkpoint(model, path, d):
        if path == BOUNDARY.with_suffix(".npz"):
            d = dict(d, rows=[None] * d["parent_serial"] + d["rows"])
        return restore(model, path, d)

    def play(*v, **kw):
        model = v[10]
        stable = list(model.priors.online)
        r = ordinary(*v, **kw)
        paid, missed = contexts(r)
        possible = select(paid, errors)
        selected = set(possible) if args.policy == "repair" else set()
        learned = [
            s
            for s in model.priors.online
            if s[2][:2] == ("live", model.serial) and s[2][2] in selected
        ]
        fast = r["memory"]["after"]
        model.priors.online.clear()
        model.priors.online.extend(stable)
        model.priors.online.extend(learned)
        r["memory"]["after"] = model.priors.digest()
        miss = None if missed is None else missed.tolist()
        r["retention"] = dict(
            fast=fast,
            paid_contexts=len(paid),
            prior_misses=len(errors),
            eligible=possible,
            stored=len(learned),
            miss=miss,
        )
        if miss is not None:
            errors.append(miss)
        return r

    rank = season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with (
        enabled(),
        patch.object(course, "PLAN", PLAN),
        patch.object(course, "resume", checkpoint),
        patch.object(course.mpc, "play", play),
        patch.object(
            course.mpc, "MPC", lambda *v, **kw: season.Player(*v, coverage=rank, **kw)
        ),
    ):
        course.run(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy", choices=("plan", "repair", "episodic"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.add_argument("--resume", action="store_true")
    p.set_defaults(mode="live", carry=BOUNDARY, n=23, cap=240, deck="practice")
    a = p.parse_args()
    a.out = ROOT / (a.policy + ".json.gz")
    plan() if a.policy == "plan" else run(a)
