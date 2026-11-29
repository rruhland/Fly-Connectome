"""Test earned motor reuse during uninterrupted play after naturally short practice."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import tt198_reused_motion_credit as reuse, tt211_open_short_scaffold as short
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import records, summarize
from .tt179_generalization_curve import coverage

ROOT = Path("artifacts/tt223_short_practice_reuse")
PLAN = ROOT / "protocol.json"
LIVE = ROOT / "live.json.gz"
EXAM = ROOT / "exam.json.gz"


def seal():
    p = short.checked()
    ordinary = _read(short.LIVE)
    if ordinary["cards"] != p["practice"] or len(ordinary["rows"]) != short.N:
        raise ValueError("The matched ordinary continuation has not finished")
    if ordinary["rows"][0]["memory"]["before"] != p["starting_digest"]:
        raise ValueError("Different short-practice source")
    design = dict(
        practice=p["practice"],
        assessment=p["assessment"],
        source=_hash(short.START),
        weights=_hash(short.weights(short.START)),
        control=_hash(short.LIVE),
        assignment=_hash(short.PLAN),
        rule=(
            "Start from the exact 294-receive, at-most-three-own-returns practice bank, with empty reuse history. "
            "In all 32 complete TT211 training games, also record whether actually reissued prior joint motions paid or missed, "
            "using the original TT198 lookup, budget and retention. Compare to the existing ordinary learner on the same "
            "bank and full assignment. Freeze the endpoint and test all 16 TT211 held releases with new streams. "
            "Report the full score distribution, both players, common incoming rescues and losses, retained performance, "
            "and chronological blocks. Advance to larger testing if the live and held totals improve without fewer held "
            "games reaching 15 and both held halves retain at least their original totals. Preserve any 68+ rally replay."
        ),
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists() and _read(PLAN) != design:
        raise ValueError("Assignment changed")
    _write(PLAN, design)


def run(stage, feeds):
    p = _read(PLAN)
    if (
        _hash(short.START),
        _hash(short.weights(short.START)),
        _hash(short.PLAN),
        _hash(short.LIVE),
    ) != (p["source"], p["weights"], p["assignment"], p["control"]):
        raise ValueError("Short-trained source or comparator changed")
    training = stage == "live"
    deck = "practice" if training else "assessment"
    src = short.START if training else LIVE
    out = LIVE if training else EXAM
    if training:
        history = reuse.examples(_read(out)["rows"]) if out.exists() else []
    else:
        completed = reuse.course.rows(src, p["practice"], False)
        history = reuse.examples(completed)
        _write(ROOT / "final-reuse.json", history[-reuse.CAPACITY :])

    def actor(*args, **kwargs):
        return reuse.Player(*args, prior_examples=history, **kwargs)

    a = argparse.Namespace(
        feeds=feeds,
        cap=240,
        n=len(p[deck]),
        mode="live" if training else "frozen",
        deck=deck,
        resume=out.exists(),
    )
    with (
        patch.object(short.season, "Player", actor),
        patch.object(short.course, "_checkpoint_writer", lambda _a: short.CourseGzip()),
    ):
        short.drill.history.learner.evaluate(a, src, PLAN, out)
    records(out, PLAN, deck)


def report():
    p = _read(PLAN)
    result = {}
    for deck, control, out, is_frozen in (
        ("practice", short.LIVE, LIVE, False),
        ("assessment", short.output("after"), EXAM, True),
    ):
        cards = p[deck]
        a, b = (reuse.course.rows(f, cards, is_frozen) for f in (control, out))
        if is_frozen:
            for dataset, src in ((a, control.parent / "live.json.gz"), (b, LIVE)):
                if dataset[0]["memory"]["before"] != _read(src)["rows"][-1]["memory"][
                    "after"
                ] or reuse.examples(dataset):
                    raise ValueError("Exam did not retain the attained state")
        elif a[0]["memory"]["before"] != b[0]["memory"]["before"]:
            raise ValueError("Practice started from different motor banks")
        parts = []
        for i in (0, len(cards) // 2):
            s = slice(i, i + len(cards) // 2)
            parts.append(
                {
                    k: summarize(cards[s], v[s])
                    for k, v in (("ordinary", a), ("reuse", b))
                }
            )
        result[deck] = dict(
            ordinary=summarize(cards, a),
            reuse=summarize(cards, b),
            halves=parts,
            paired=short.compared(cards, a, b),
            coverage={k: coverage(v) for k, v in (("ordinary", a), ("reuse", b))},
        )
    a, b = (result["assessment"][k] for k in ("ordinary", "reuse"))
    result["advance"] = bool(
        b["own"] > a["own"]
        and b["at_least_15"] >= a["at_least_15"]
        and all(
            x["reuse"]["own"] >= x["ordinary"]["own"]
            for x in result["assessment"]["halves"]
        )
        and result["practice"]["reuse"]["own"] > result["practice"]["ordinary"]["own"]
    )
    _write(ROOT / "results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", "live", "exam", "report"))
    parser.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    a = parser.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "report":
        report()
    else:
        run(a.stage, a.feeds)
