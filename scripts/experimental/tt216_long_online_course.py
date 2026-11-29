"""Carry the confirmed reuse learner through 216 new full games and measure retained skill."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt207_reuse_retention as transfer
from .tt31_curriculum import card
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import summarize
from .tt179_generalization_curve import coverage, transition

base = transfer.trial
ROOT = Path("artifacts/tt216_long_online_course")
PLAN = ROOT / "protocol.json"
SOURCE = transfer.SOURCES["reuse"]
BLOCK = 72
N = 3 * BLOCK
SCREEN = 16


def seal(feeds):
    if not _read(transfer.ROOT / "results.json")["improved"]:
        raise ValueError("The prospective held retention criterion did not pass")
    bench = base.course.campaign.stream.learner.trial
    arena = bench.course
    files = [arena.mpc.BANK, arena.PRACTICE]
    excluded = {
        v["card"]["id"]
        for p in files
        for v in _read(p.with_suffix(".json"))["practice"]
    }
    exam = _read(transfer.PLAN)["assessment"]
    excluded.update(c["id"] for c in exam)
    for p in (base.course.START, SOURCE):
        d = _read(p)
        excluded.update(c["id"] for c in d["cards"][: len(d["rows"])])
    pool = sorted(
        {s["id"] for s in bench.opening_candidates(arena.mpc.measured_launches(feeds))}
        - excluded
    )
    rng = np.random.default_rng(216291126)
    selected = rng.choice(pool, BLOCK, replace=False)
    games = []
    for _ in range(3):
        for i in rng.permutation(selected):
            c = card(int(i), "full", len(games), int(rng.integers(1, 2**30)))
            games.append(
                dict(
                    c,
                    opening="random",
                    profile="reach",
                    reply_seed=int(rng.integers(1, 2**30)),
                )
            )
    if any(len({c[k] for c in games}) != N for k in ("seed", "reply_seed")):
        raise ValueError("Repeated opponent stream")
    plan = dict(
        practice=games,
        assessment=exam,
        source=_hash(SOURCE),
        bank=_hash(SOURCE.with_suffix("").with_suffix(".npz")),
        labels=_hash(transfer.CACHE),
        feeds=_hash(feeds),
        confirmation=_hash(transfer.ROOT / "results.json"),
        eligibility=len(pool),
        excluded=sorted(excluded),
        rule=(
            "Starting at the exact post-24 reuse learner which passed its predeclared held generalization criterion, "
            "play a chronological 216-point real-time simulation course on the original centered SO-101. "
            "Every earned motor fragment and last 256 reuse outcomes carry normally across points. All starts count. "
            "No difficulty steering, no opponent target resampling, no rewinding, and no computer-selected best checkpoint "
            "during this course. Each of 72 measured releases recurs three times in fresh random order with independent "
            "full-range random first and later opponent streams at each visit. The 72 releases exclude the two immediate "
            "ancestor courses, explicit initial demonstration sources and all 24 reserved test IDs. Older lineage may "
            "have seen a recording. Early frozen twin gets first 16 exactly matching scheduled streams. Frozen clones "
            "at 72 and 216 games play all 24 common held fresh-stream exam cards, already tested at entrance. Verify "
            "each score, every bounded source hash and state continuation. Show gains and regressions by release and "
            "common arrival, late-stage consistency, both players, coverage, CPU and all zero games. A record requires "
            "independent unbroken single-launch replay and clearance. Performance on all draws remains part of the result."
        ),
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Course assignment changed")
    _write(PLAN, plan)


def run(a):
    p = _read(PLAN)
    if any(
        _hash(f) != p[k]
        for f, k in (
            (SOURCE, "source"),
            (SOURCE.with_suffix("").with_suffix(".npz"), "bank"),
            (transfer.CACHE, "labels"),
            (a.feeds, "feeds"),
        )
    ):
        raise ValueError("Practice lineage changed")
    age = {"exam72": BLOCK, "exam216": N}.get(a.stage, 0)
    src = ROOT / f"live-{age:02d}.json.gz" if age else SOURCE
    prior = _read(transfer.CACHE)
    if age:
        s = _read(src)
        if len(s["rows"]) != age or s["cards"] != p["practice"]:
            raise ValueError("Missing actual checkpoint")
        prior += base.examples(s["rows"])
    a.n = len(p["assessment"]) if age else N if a.stage == "live" else SCREEN
    a.mode = "live" if a.stage == "live" else "frozen"
    a.deck = "assessment" if age else "practice"
    out = ROOT / (a.stage + ".json.gz")
    a.resume = out.exists()
    if a.resume and a.mode == "live":
        prior += base.examples(_read(out)["rows"])

    def actor(*v, **kw):
        return base.Player(*v, prior_examples=prior, **kw)

    learner = base.course.campaign.stream.learner
    with patch.object(learner.season, "Player", actor):
        learner.evaluate(a, src, PLAN, out)


def report():
    p = _read(PLAN)
    cards = p["practice"]
    live = base.course.rows(ROOT / "live.json.gz", cards, False)
    frozen = base.course.rows(ROOT / "frozen.json.gz", cards[:SCREEN], True)
    if live[0]["memory"]["before"] != frozen[0]["memory"]["before"]:
        raise ValueError("Different initial motor bank")
    visits = []
    release_scores = []
    for i in range(0, N, BLOCK):
        rows = live[i : i + BLOCK]
        visits.append(
            dict(scores=summarize(cards[i : i + BLOCK], rows), coverage=coverage(rows))
        )
        release_scores.append(
            {
                c["id"]: r["score"]["learner"]
                for c, r in zip(cards[i : i + BLOCK], rows, strict=True)
            }
        )
    exams = {}
    for age, path in (
        (0, transfer.ROOT / "reuse.json.gz"),
        (BLOCK, ROOT / "exam72.json.gz"),
        (N, ROOT / "exam216.json.gz"),
    ):
        exam = base.course.rows(path, p["assessment"], True)
        src = live[age - 1]["memory"]["after"] if age else live[0]["memory"]["before"]
        if exam[0]["memory"]["before"] != src or base.examples(exam):
            raise ValueError("Held test motor or reuse memory differs")
        exams[age] = exam
    cache = (_read(transfer.CACHE) + base.examples(live))[-base.CAPACITY :]
    _write(ROOT / "final-reuse.json", cache)
    _write(
        ROOT / "results.json",
        dict(
            live=summarize(cards, live),
            visits=visits,
            live_revisits=[
                transition(a, b) for a, b in zip(release_scores, release_scores[1:])
            ],
            early_frozen=summarize(cards[:SCREEN], frozen),
            early_live=summarize(cards[:SCREEN], live[:SCREEN]),
            active_effect=base.course.campaign.compare(
                cards[:SCREEN], frozen, live[:SCREEN]
            ),
            held={k: summarize(p["assessment"], v) for k, v in exams.items()},
            held_vs_entrance={
                k: base.course.campaign.compare(p["assessment"], exams[0], exams[k])
                for k in (BLOCK, N)
            },
            emergence=base.course.campaign.exposure_curve(live),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("seal", "live", "frozen", "exam72", "exam216", "report")
    )
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(cap=240)
    a = p.parse_args()
    if a.stage == "seal":
        seal(a.feeds)
    elif a.stage == "report":
        report()
    else:
        run(a)
