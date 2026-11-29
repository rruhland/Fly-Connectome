"""Combine attainable-mistake practice with regulation joint exploration, then remove both teachers."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt53_responsive_school as school
from . import tt148_replicate_teaching as teaching
from .tt4_transfer_trial import _hash, _read, _write
from .tt54_training_speedups import enabled
from .tt80_course_report import matched_subset
from .tt111_course_report import paired_delta, summarize, validate

ROOT = Path("artifacts/tt164_adaptive_motor_practice")
PLAN = ROOT / "protocol.json"
BUDGET = 192


def seal():
    train = school.ROOT / "responsive-live.json.gz"
    control = school.ROOT / "responsive-frozen.json.gz"
    transfer = school.ROOT / "responsive-transfer.json.gz"
    baseline = _read(control)
    if _read(train)["exposure"]["budget"] != BUDGET or len(baseline["rows"]) != 24:
        raise ValueError("Incomplete matched practice or assessment")
    packet = dict(
        practice_control=_hash(train),
        assessment_control=_hash(control),
        live_control=_hash(transfer),
        practice_bank=_hash(school.season.CARRY),
        calibration=_hash(teaching.ROOT / "compatibility.json"),
        assessment=baseline["cards"],
        budget=BUDGET,
        rule="Practice on the exact TT53 responsive school's continuously drawn difficulty distribution with its existing 192 eligible physical opponent-return budget and the same carried bank. The only intervention is the TT124 regulation joint-search teacher during those practice games. Record all its actual searched/issued motions and achieved rewards. Measure additional CPU relative to the original responsive course. Finish the final point and use the original TT53 credit cutoff. Practice points are ineligible for the uniform-opponent rally goal. Remove both teachers for the same 24 standard full-range frozen games on eight previously assigned openings with three reply streams. If the new bank improves mean returns, maintains the median, and does not increase zeroes versus responsive practice alone, resume cheap normal online learning on the first 32 comparison transfer games. These historical benchmark exams have informed research and are not a blind replication.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != packet:
        raise ValueError("Changed practice design")
    _write(PLAN, packet)


def train_or_exam(a):
    a.kind = "responsive"
    a.budget = BUDGET
    a.mode = dict(train="live", exam="frozen", transfer="transfer")[a.stage]
    a.resume = False
    a.games = 32
    out = ROOT / f"responsive-{a.mode}.json.gz"
    if out.exists():
        doc = _read(out)
        if a.stage == "train" and doc.get("exposure", {}).get("budget") == BUDGET:
            return
        if a.stage != "train" and len(doc["rows"]) == (
            24 if a.stage == "exam" else a.games
        ):
            return
        raise ValueError(
            "Partial output exists; verify its training history before restarting"
        )
    if a.stage == "transfer" and not _read(ROOT / "assessment.json")["advance"]:
        return
    if a.stage != "train":
        with enabled(), patch.object(school, "ROOT", ROOT):
            school.run(a)
        return
    play = school.course.mpc.play

    def search_and_record(*args):
        actor = args[10]
        if actor.population is None:
            actor.population = teaching.pilot.TimedPopulation(
                teaching.tt.opt.MotorPrior(), args[4], args[5], args[3]
            )
        row = play(*args)
        row["extra_search"] = actor.expanded
        return row

    with (
        enabled(),
        patch.object(school, "ROOT", ROOT),
        patch.object(school.season, "Player", teaching.Teacher),
        patch.object(teaching.tt.opt, "RNG", teaching.tt.SALT),
        patch.object(school.course.mpc, "play", search_and_record),
    ):
        school.run(a)


def report(stage):
    design = _read(PLAN)
    label = "frozen" if stage == "report" else "transfer"
    if label == "transfer" and not _read(ROOT / "assessment.json")["advance"]:
        return
    n = 24 if label == "frozen" else 32
    source = school.ROOT / f"responsive-{label}.json.gz"
    expected = design["assessment_control" if label == "frozen" else "live_control"]
    if expected != _hash(source):
        raise ValueError("Comparison changed")
    control, lesson = [_read(p) for p in (source, ROOT / source.name)]
    cards = lesson["cards"][:n]
    if control["cards"][:n] != cards or len(lesson["rows"]) != n:
        raise ValueError("Incomplete or different exam")
    u, v = control["rows"][:n], lesson["rows"]
    for rows in (u, v):
        for c, r in zip(cards, rows, strict=True):
            validate(c, r)
            if label == "frozen" and r["memory"]["before"] != r["memory"]["after"]:
                raise ValueError("Frozen exam learned")
    summaries = [summarize(cards, rows) for rows in (u, v)]
    a, b = summaries
    train = _read(ROOT / "responsive-live.json.gz")
    prior = _read(school.ROOT / "responsive-live.json.gz")
    if (
        train["exposure"]["budget"] != prior["exposure"]["budget"]
        or train["exposure"]["budget"] != BUDGET
    ):
        raise ValueError("Different training budgets")
    notes = [s for row in train["rows"] for s in row["extra_search"]]
    result = dict(
        practice=dict(
            eligible=BUDGET,
            actual_opponent=[d["exposure"]["total"] for d in (prior, train)],
            cpu_seconds=[
                sum(r["runtime_cpu_s"] for r in d["rows"]) for d in (prior, train)
            ],
            windows=len(notes),
            issued=sum(bool(s["issued"]) for s in notes),
            search_cpu=sum(s["cpu_s"] for s in notes),
        ),
        control=a,
        combined=b,
        paired=paired_delta(
            [
                j["score"]["learner"] - i["score"]["learner"]
                for i, j in zip(u, v, strict=True)
            ]
        ),
        shared=matched_subset(u, v),
        advance=b["own"] > a["own"]
        and b["median"] >= a["median"]
        and b["zero"] <= a["zero"],
    )
    releases = np.array([c["id"] for c in cards])
    differences = np.array(
        [
            j["score"]["learner"] - i["score"]["learner"]
            for i, j in zip(u, v, strict=True)
        ]
    )
    means = [differences[releases == release].mean() for release in np.unique(releases)]
    resampled = (
        np.random.default_rng(530371).choice(means, (10000, len(means))).mean(axis=1)
    )
    result["paired_by_release"] = dict(
        release_count=len(means),
        mean=float(np.mean(means)),
        interval=np.quantile(resampled, [0.025, 0.975]).tolist(),
    )
    _write(
        ROOT / ("assessment.json" if label == "frozen" else "retention.json"), result
    )


def verify():
    from .tt143_matched_rescue import verify as replay

    src = "responsive-frozen.json.gz"
    roster = _read(ROOT / src)["cards"]
    replay(
        {"school": school.ROOT / src, "combined": ROOT / src},
        roster,
        _read(ROOT / "assessment.json")["shared"]["outcomes"],
        ROOT,
        "shared",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=("seal", "train", "exam", "report", "transfer", "retention", "verify"),
    )
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(cap=240)
    args = p.parse_args()
    if args.stage == "seal":
        seal()
    elif args.stage == "verify":
        verify()
    elif args.stage in ("report", "retention"):
        report(args.stage)
    else:
        train_or_exam(args)
