"""Continue the attained stock learner on new measured opening flights outside the old envelope."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt187_continued_ordinary_skill as training
from .tt4_transfer_trial import _hash, _read, _write
from .tt31_curriculum import card, opening_candidates
from .tt111_course_report import summarize
from .tt120_native_continuation import ContinuePlayer
from .tt165_rally_age import offers

ROOT = Path("artifacts/tt200_new_recorded_flights")
PLAN = ROOT / "protocol.json"
SOURCE = training.ROOT / "live.json.gz"
FIELDS = ("pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z")
LOW = np.array([-.45, -1.9, .15, -1.70, 2.75, -.40])
HIGH = np.array([.45, -.55, .68, 1.70, 6.50, 3.])
SIZE = 64
SCREEN = 16


def seal(feeds):
    trial = training.campaign.stream.learner.trial
    shots = trial.course.mpc.measured_launches(feeds)
    normal = {s["id"] for s in opening_candidates(shots)}
    excluded = set(_read(training.confirmation.PLAN)["exclusions"])
    for path, group in ((training.PLAN, "practice"), (training.PLAN, "assessment"),
                        (training.confirmation.PLAN, "assessment")):
        excluded.update(c["id"] for c in _read(path)[group])
    for path in (trial.course.mpc.BANK, trial.course.PRACTICE):
        excluded.update(r["card"]["id"] for r in _read(path.with_suffix(".json"))["practice"])
    margin = .1 * (HIGH - LOW)
    pool = []
    for i, shot in sorted(shots.items()):
        x = np.array([shot[k] for k in FIELDS])
        if i in normal or i in excluded or np.all((x > LOW) & (x < HIGH)):
            continue
        if np.all((x > LOW - margin) & (x < HIGH + margin)):
            pool.append(i)
    if len(pool) < SIZE:
        raise ValueError("Insufficient unexposed measured flights outside the original range")
    rng = np.random.default_rng(200291126)
    roster = [
        dict(card(int(i), "full", j, int(rng.integers(1, 2**30))),
             profile="reach", opening="random", reply_seed=int(rng.integers(1, 2**30)))
        for j, i in enumerate(rng.choice(pool, SIZE, replace=False))
    ]
    d = dict(
        practice=roster, feeds=_hash(feeds), old_assignment=_hash(training.PLAN),
        eligible_new_measurements=len(pool), outside_old_capture_ranges=list(FIELDS),
        old_lower=LOW.tolist(), old_upper=HIGH.tolist(), added_margin_each_end=margin.tolist(),
        excluded=sorted(excluded | normal),
        rule=(
            "After exactly 48 + 96 ordinary online practice points, continue the same attained "
            "stock SO-101 with no reset of learned movements into 64 unique measured human "
            "release recordings. Each lies outside the old opening range on at least one "
            "coordinate, within a 10%-of-width extension on each end of all six coordinates. "
            "Select without any simulated scouting, reachability estimates, role, or outcome. "
            "The first and every subsequent TT37 target still span the unmodified standard "
            "four-dimensional range; only the initial ball feeding the opponent changes. "
            "These are simulated responses to recorded human shots, not rallies with humans. "
            "Compare the first 16 complete games to the identical starting bank frozen at 144, "
            "and the earlier bank frozen at 48. If fewer than half of the first 16 frozen-144 "
            "games deliver a legal opening, stop live practice at 16 and report the feed limitation. "
            "Otherwise complete all 64 actual games. Evaluate exposure, both players, conditional "
            "and all-start failures, shot coverage, and progress to 5/15/100."
        ),
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != d:
        raise ValueError("Changed broad recorded-flight assignment")
    _write(PLAN, d)


def opening_offered(r):
    attempts = r["placements"]["delivered"]
    return bool(attempts and attempts[0].get("near_bounce"))


def run(a):
    d = _read(PLAN)
    if _hash(a.feeds) != d["feeds"] or _hash(training.PLAN) != d["old_assignment"]:
        raise ValueError("Changed recordings or practice ancestry")
    if a.stage != "frozen48":
        training.rows(SOURCE, _read(training.PLAN)["practice"], False)
    source = training.START if a.stage == "frozen48" else SOURCE
    a.n = SCREEN
    if a.stage == "live":
        screened = training.rows(ROOT / "frozen144.json.gz", d["practice"][:SCREEN], True)
        if sum(map(opening_offered, screened)) >= SCREEN // 2:
            a.n = SIZE
    output = ROOT / (a.stage + ".json.gz")
    a.mode = "live" if a.stage == "live" else "frozen"
    a.resume = output.exists()
    with patch.object(training.campaign.stream.learner.season, "Player", ContinuePlayer):
        training.campaign.stream.learner.evaluate(a, source, PLAN, output)


def report():
    d = _read(PLAN)
    groups, metrics = {}, {}
    for mode in ("frozen48", "frozen144", "live"):
        path = ROOT / (mode + ".json.gz")
        cards = _read(path)["cards"]
        n = SIZE if mode == "live" and metrics["frozen144"]["legal_opening_offers"] >= SCREEN // 2 else SCREEN
        if len(cards) != n or cards != d["practice"][:n]:
            raise ValueError("Changed opening or reply")
        rows = training.rows(path, cards, mode != "live")
        groups[mode] = rows
        metrics[mode] = summarize(cards, rows)
        metrics[mode]["legal_opening_offers"] = sum(map(opening_offered, rows))
        region = Counter()
        for r in rows:
            for _, band, paid in offers(r):
                region[band + "_offers"] += 1
                region[band + "_paid"] += paid
        metrics[mode]["common_plane"] = region
    if groups["live"][0]["memory"]["before"] != groups["frozen144"][0]["memory"]["before"]:
        raise ValueError("Active and frozen starts diverged")
    compare = lambda a,b:training.campaign.compare(d["practice"][:SCREEN], groups[a][:SCREEN], groups[b][:SCREEN])
    _write(ROOT / "results.json", dict(groups=metrics, frozen48_to_144=compare("frozen48","frozen144"),
                                      frozen144_to_live=compare("frozen144","live"),
                                      milestones=training.campaign.exposure_curve(groups["live"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "frozen48", "frozen144", "live", "report"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(cap=240,deck="practice")
    a = p.parse_args()
    if a.stage == "seal":
        seal(a.feeds)
    elif a.stage == "report":
        report()
    else:
        run(a)
