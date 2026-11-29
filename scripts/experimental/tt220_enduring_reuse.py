"""Finish the four-block, matched 96-game reuse course and its final retention exam."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import tt210_remember_successful_reuse as older
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import summarize
from .tt179_generalization_curve import coverage

base = older.base
ROOT = Path("artifacts/tt220_enduring_reuse")
PLAN = ROOT / "protocol.json"
PREFIX = [
    base.ROOT / "live.json.gz",
    older.previous.ROOT / "actual.json.gz",
    older.ROOT / "recent.json.gz",
]
SOURCE = PREFIX[-1]
CACHE = older.ROOT / "recent-reuse.json"


def seal():
    plan = _read(base.course.PLAN)
    previous = None
    for j, f in enumerate(PREFIX):
        rows = base.course.rows(f, plan["practice"][24 * j : 24 * (j + 1)], False)
        if previous is not None and rows[0]["memory"]["before"] != previous:
            raise ValueError("Interrupted motor training")
        previous = rows[-1]["memory"]["after"]
    if [label for p in PREFIX for label in base.examples(_read(p)["rows"])][
        -base.CAPACITY :
    ] != _read(CACHE):
        raise ValueError("Interrupted label memory")
    spec = dict(
        practice=plan["practice"][72:],
        assessment=plan["assessment"],
        source=_hash(SOURCE),
        bank=_hash(SOURCE.with_suffix("").with_suffix(".npz")),
        cache=_hash(CACHE),
        history=[_hash(p) for p in PREFIX],
        rule=(
            "Finish the entire original 96-game TT187 assignment with the continuous TT198 earned-use learner. "
            "Follow the original working-memory policy throughout. The expanded TT210 remember branch is separate. "
            "After 72 chronological matches the three block totals cross 151/119/165 versus ordinary 129/143/126. "
            "Play every remaining game, freeze the actual final checkpoint and reuse memory on all 24 original "
            "TT187 retention exam streams, and compare to the original ordinary 96-game course with exactly matched "
            "assignments throughout. The first 48 games of the teacher-derived ordinary parent precede these 96. "
            "The separate TT216 course instead starts at the first 24-game checkpoint on newly generated draws."
        ),
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != spec:
        raise ValueError("Changed full course")
    _write(PLAN, spec)


def run(a):
    p = _read(PLAN)
    if (
        [_hash(f) for f in PREFIX] != p["history"]
        or _hash(CACHE) != p["cache"]
        or _hash(SOURCE.with_suffix("").with_suffix(".npz")) != p["bank"]
    ):
        raise ValueError("Course ancestry changed")
    src = SOURCE
    labels = _read(CACHE)
    out = ROOT / (a.stage + ".json.gz")
    a.resume = out.exists()
    if a.stage == "exam":
        src = ROOT / "live.json.gz"
        labels += base.examples(base.course.rows(src, p["practice"], False))
    elif a.resume:
        labels += base.examples(_read(out)["rows"])
    a.deck = "practice" if a.stage == "live" else "assessment"
    a.mode = "live" if a.stage == "live" else "frozen"

    def actor(*v, **kw):
        return base.Player(*v, prior_examples=labels, **kw)

    learner = base.course.campaign.stream.learner
    with patch.object(learner.season, "Player", actor):
        learner.evaluate(a, src, PLAN, out)


def report():
    p = _read(base.course.PLAN)
    cards = p["practice"]
    exam = p["assessment"]
    rows = []
    for i, f in enumerate(PREFIX + [ROOT / "live.json.gz"]):
        part = base.course.rows(f, cards[24 * i : 24 * (i + 1)], False)
        if rows and part[0]["memory"]["before"] != rows[-1]["memory"]["after"]:
            raise ValueError("Game boundary reset")
        rows.extend(part)
    baseline = base.course.rows(base.course.ROOT / "live.json.gz", cards, False)
    held = base.course.rows(ROOT / "exam.json.gz", exam, True)
    control = base.course.rows(base.course.ROOT / "exam.json.gz", exam, True)
    if (
        baseline[0]["memory"]["before"] != rows[0]["memory"]["before"]
        or held[0]["memory"]["before"] != rows[-1]["memory"]["after"]
        or base.examples(held)
    ):
        raise ValueError("Incorrect initial or final learned state")
    _write(ROOT / "final-reuse.json", base.examples(rows)[-base.CAPACITY :])
    comparison = base.course.campaign.compare
    _write(
        ROOT / "results.json",
        dict(
            live={
                k: summarize(cards, v)
                for k, v in (("reuse", rows), ("ordinary", baseline))
            },
            blocks=[
                {
                    "reuse": summarize(cards[i : i + 24], rows[i : i + 24]),
                    "ordinary": summarize(cards[i : i + 24], baseline[i : i + 24]),
                }
                for i in range(0, 96, 24)
            ],
            coverage={"reuse": coverage(rows), "ordinary": coverage(baseline)},
            all_pairs=comparison(cards, baseline, rows),
            retained={
                k: summarize(exam, v)
                for k, v in (("reuse", held), ("ordinary", control))
            },
            retained_pairs=comparison(exam, control, held),
            accepted_use_labels=len(base.examples(rows)),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "live", "exam", "report"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(n=24, cap=240, fresh_practice_draws=True)
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "report":
        report()
    else:
        run(a)
