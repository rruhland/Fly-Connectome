"""Compare the two update schedules at the end of 144 matched practice games."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import tt187_continued_ordinary_skill as main
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import summarize, validate
from .tt120_native_continuation import ContinuePlayer

ROOT = Path("artifacts/tt193_retained_timescale")
PLAN = ROOT / "protocol.json"
SOURCE = main.stable.ROOT / "stable.json.gz"


def seal():
    practice = _read(main.PLAN)
    training = _read(SOURCE)
    main.rows(SOURCE, practice["practice"], False)
    if set(c["id"] for c in training["cards"]) & {c["id"] for c in practice["assessment"]}:
        raise ValueError("Evaluation and training releases overlapped")
    bank = SOURCE.with_suffix("").with_suffix(".npz")
    if _hash(bank) != training["checkpoint_sha256"]:
        raise ValueError("Final memory does not match its training tape")
    plan = dict(
        assessment=practice["assessment"],
        roster_sha256=_hash(main.PLAN),
        source_sha256=_hash(SOURCE),
        bank_sha256=_hash(bank),
        rule=(
            "Compare the 144-game final phase-dependent and immediate motor memories under "
            "one frozen ordinary scoring and search controller, on precisely the 24 retention "
            "release IDs and original draws determined in TT187 before either exam. Neither "
            "schedule may update during this exam. Include every game and missed opening, "
            "score both players and compare physically common opportunities. Both 144-game "
            "courses used the same releases and draw assignments in every practice game. "
            "The exam is retrospective with respect to their 48-game retention evidence."
        ),
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Assignment changed")
    _write(PLAN, plan)


def run(a):
    d = _read(PLAN)
    bank = SOURCE.with_suffix("").with_suffix(".npz")
    if _hash(SOURCE) != d["source_sha256"] or _hash(bank) != d["bank_sha256"]:
        raise ValueError("Source has changed since assignment")
    out = ROOT / "frozen.json.gz"
    a.deck = "assessment"
    a.mode = "frozen"
    a.n = len(d[a.deck])
    a.resume = out.exists()
    with patch.object(main.campaign.stream.learner.season, "Player", ContinuePlayer):
        main.campaign.stream.learner.evaluate(a, SOURCE, PLAN, out)


def report():
    d = _read(PLAN)
    cards = d["assessment"]
    if _hash(main.PLAN) != d["roster_sha256"] or cards != _read(main.PLAN)["assessment"]:
        raise ValueError("Mismatched held exam")
    groups = {}
    for label, parent, exam in (
        ("phase_dependent", SOURCE, ROOT / "frozen.json.gz"),
        ("immediate", main.ROOT / "live.json.gz", main.ROOT / "exam.json.gz"),
    ):
        rows = main.rows(exam, cards, True)
        if rows[0]["memory"]["before"] != _read(parent)["rows"][-1]["memory"]["after"]:
            raise ValueError("Exam did not start from the attained memory")
        for card, row in zip(cards, rows, strict=True):
            validate(card, row)
        groups[label] = rows
    _write(
        ROOT / "results.json",
        dict(
            scores={k: summarize(cards, rows) for k, rows in groups.items()},
            phase_to_immediate=main.campaign.compare(
                cards, groups["phase_dependent"], groups["immediate"]
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "run", "report"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(cap=240)
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "run":
        run(a)
    else:
        report()
