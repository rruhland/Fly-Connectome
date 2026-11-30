"""Test whether the benefit of short practice lasts through three full visits to a release roster."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import tt211_open_short_scaffold as short
from . import tt229_matched_curriculum_retention as earlier
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import records, summarize
from .tt179_generalization_curve import coverage, transition

ROOT = Path("artifacts/tt230_sustained_short_origin")
PLAN = ROOT / "protocol.json"
LIVE = ROOT / "live.json.gz"
N = 64


def seal():
    exam = _read(short.ROOT / "results.json")
    if exam["held"]["after"]["own"] <= exam["held"]["before"]["own"]:
        raise ValueError("The first retained improvement was absent")
    full_cards = _read(short.full.PLAN)["practice"]
    first = _read(short.LIVE)
    if (
        len(full_cards) != 96
        or full_cards[:32] != first["cards"]
        or len(first["rows"]) != 32
    ):
        raise ValueError("Different first block")
    p = dict(
        practice=full_cards[32:],
        assessment=_read(short.PLAN)["assessment"],
        source=_hash(short.LIVE),
        initial_weights=_hash(short.weights(short.LIVE)),
        other_course=_hash(short.FULL_LIVE),
        exams=_hash(earlier.PLAN),
        rule=(
            "Resume the short-trained arm immediately after its qualifying 32 full games. Finish exactly the other "
            "64 complete matches of the archived 96-game course, with the original ordinary online reward update. "
            "Keep all zeros, all repeats of release ID, fresh independent first and subsequent aims at every visit. "
            "Both learners received 294 earlier real practice opportunities and the same three visits to the 32 "
            "measured releases. Compare every block, all common incoming chances, the progression across distinct "
            "streams, and the short learner's retained motor bank across ages 0/32/96. At age 96 freeze both "
            "actual motor banks on all 16 TT211 held streams so the sustainability comparison is on the same test. "
            "The benchmark remains full native points up to the normal 240 alternating-return safety cap."
        ),
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != p:
        raise ValueError("Changed follow-up after sealing")
    _write(PLAN, p)


def run(stage, feeds):
    p = _read(PLAN)
    if (
        _hash(short.LIVE) != p["source"]
        or _hash(short.weights(short.LIVE)) != p["initial_weights"]
        or _hash(short.FULL_LIVE) != p["other_course"]
    ):
        raise ValueError("Starting or comparison course changed")
    training = stage == "live"
    src = (
        short.LIVE if training else LIVE if stage == "short-final" else short.FULL_LIVE
    )
    deck = "practice" if training else "assessment"
    dst = ROOT / (stage + ".json.gz")
    a = argparse.Namespace(
        n=len(p[deck]),
        deck=deck,
        mode="live" if training else "frozen",
        cap=240,
        feeds=feeds,
        resume=dst.exists(),
        fresh_practice_draws=training,
    )
    with patch.object(short.season, "Player", short.ContinuePlayer):
        short.drill.history.learner.evaluate(a, src, PLAN, dst)
    records(dst, PLAN, deck)


def report():
    p = _read(PLAN)
    all_cards = _read(short.full.PLAN)["practice"]
    initial = _read(short.LIVE)
    learner = _read(LIVE)
    if learner["cards"] != p["practice"] or len(learner["rows"]) != N:
        raise ValueError("Incomplete additional practice")
    short.id_line(learner, p["practice"], initial["rows"][-1]["memory"]["after"], False)
    a, b = _read(short.FULL_LIVE)["rows"], initial["rows"] + learner["rows"]
    groups = {}
    for name, rows in (("ordinary", a), ("short", b)):
        runs = []
        releases = []
        for ix in (0, 32, 64):
            cards, window = all_cards[ix : ix + 32], rows[ix : ix + 32]
            runs.append(dict(score=summarize(cards, window), coverage=coverage(window)))
            releases.append(
                {
                    c["id"]: r["score"]["learner"]
                    for c, r in zip(cards, window, strict=True)
                }
            )
        groups[name] = dict(
            visits=runs,
            by_release=[transition(l, r) for l, r in zip(releases, releases[1:])],
            all=summarize(all_cards, rows),
        )
    held = p["assessment"]
    tests = {}
    for n, parent, src in (
        ("short", short.ROOT, LIVE),
        ("ordinary", earlier.ROOT, short.FULL_LIVE),
    ):
        final = _read(ROOT / (n + "-final.json.gz"))
        short.id_line(final, held, _read(src)["rows"][-1]["memory"]["after"], True)
        tests[n] = [
            _read(parent / (k + ".json.gz"))["rows"] for k in ("before", "after")
        ] + [final["rows"]]
    _write(
        ROOT / "results.json",
        dict(
            training=groups,
            paired_practice=short.compared(all_cards, a, b),
            held={n: [summarize(held, v) for v in exams] for n, exams in tests.items()},
            final_held_comparison=short.compared(
                held, tests["ordinary"][-1], tests["short"][-1]
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("seal", "live", "short-final", "ordinary-final", "report")
    )
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "report":
        report()
    else:
        run(a.stage, a.feeds)
