"""Evaluate a fully carried motor memory on fresh recorded starts and reactive replies."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt107_resume_interception as prior
from .tt4_transfer_trial import _hash, _read, _write
from .tt31_curriculum import card, opening_candidates
from .tt54_training_speedups import enabled

ROOT = Path("artifacts/tt111_fresh_continuation")
PLAN = ROOT / "course.json"
LAST = prior.ROOT / "live.json.gz"
course, season = prior.course, prior.season


def design(feeds):
    start = _read(prior.PLAN)
    previous = _read(LAST)
    if previous["cards"] != start["practice"] or len(previous["rows"]) != 96:
        raise ValueError("Expected the entire original 96-point stream")
    excluded = set(start["training_releases"]) | set(
        _read(prior.cohort.PLAN)["forbidden"]
    )
    excluded.update(c["id"] for c in previous["cards"])
    ids = sorted(
        s["id"]
        for s in opening_candidates(course.mpc.measured_launches(feeds))
        if s["id"] not in excluded
    )
    rng = np.random.default_rng(111267159)
    selected = rng.choice(ids, 192, replace=False)
    games = [
        dict(
            card(int(i), "full", j, int(rng.integers(1, 2**30))),
            profile="reach",
            opening="random",
            reply_seed=int(rng.integers(1, 2**30)),
        )
        for j, i in enumerate(selected)
    ]
    priors = {}
    for path in (LAST, prior.CARRY):
        meta = _read(path)
        bank = path.with_suffix("").with_suffix(".npz")
        if _hash(bank) != meta["checkpoint_sha256"]:
            raise ValueError("Unmatched motor archive")
        with np.load(bank) as weights:
            priors[str(path)] = dict(
                source=_hash(path), weights=_hash(bank), serial=int(weights["serial"])
            )
        if meta["rows"][-1]["memory"]["after"]["rows"] != 768:
            raise ValueError("Expected the original motor capacity")
    plan = dict(
        practice=games,
        priors=priors,
        available=len(ids),
        exclude=sorted(excluded),
        previous=_hash(prior.PLAN),
        design="192 distinct eligible measured releases absent from every prior course in this lineage. One uninterrupted chronological learning stream, starting after all 96 prior points. First 24 also evaluated with both the pre-96 and post-96 memories frozen, and a separate cold-start-of-course active comparator may use these same 24. Random far aims remain independent per legal stroke and each game ends at the ordinary physical referee or original cap. Count zeroes, all returns of each side, coverage, and threshold survival. No selection of streams within matches.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("New plan would change an assigned game")
    _write(PLAN, plan)


def run(a):
    d = _read(PLAN)
    selected = d["priors"][str(a.carry)]
    if _hash(a.carry) != selected["source"]:
        raise ValueError("Carried document differs")
    restore = course.resume

    def load(model, path, doc):
        if path == a.carry.with_suffix("").with_suffix(".npz"):
            doc = dict(
                doc, rows=[None] * (selected["serial"] - len(doc["rows"])) + doc["rows"]
            )
        return restore(model, path, doc)

    rank = season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with (
        enabled(),
        patch.object(course, "resume", load),
        patch.object(course, "PLAN", PLAN),
        patch.object(
            course.mpc, "MPC", lambda *v, **kw: season.Player(*v, coverage=rank, **kw)
        ),
    ):
        course.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("plan", "live", "before", "after", "before-live"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.add_argument("--resume", action="store_true")
    p.set_defaults(deck="practice", cap=240)
    a = p.parse_args()
    if a.phase == "plan":
        design(a.feeds)
    else:
        a.mode = "live" if a.phase in ("before-live", "live") else "frozen"
        a.carry = prior.CARRY if a.phase.startswith("before") else LAST
        a.n = 192 if a.phase == "live" else 24
        a.out = ROOT / (a.phase + ".json.gz")
        run(a)
