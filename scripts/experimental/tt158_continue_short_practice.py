"""Does the benefit of one real practice point survive further direct online learning?"""

import argparse
from pathlib import Path
import numpy as np

from . import tt143_carry_the_teacher as stream
from . import tt152_single_game_transfer as lesson
from .tt4_transfer_trial import _hash, _read, _write
from .tt80_course_report import matched_subset
from .tt111_course_report import paired_delta, summarize, validate


ROOT = Path("artifacts/tt158_continue_short_practice")
PLAN = ROOT / "protocol.json"
OUT = ROOT / "live.json.gz"


def seal():
    controls = [
        lesson.ROOT / (s + ".json.gz") for s in ("fresh-initial", "fresh-after")
    ]
    a, b = (_read(p) for p in controls)
    cards = _read(stream.PLAN)["practice"]
    if (
        len(b["rows"]) != 24
        or len(a["rows"]) != 24
        or a["cards"] != b["cards"]
        or cards[:24] != a["cards"]
    ):
        raise ValueError("Incomplete independent single-lesson comparison")
    shifts = [
        v["score"]["learner"] - u["score"]["learner"]
        for u, v in zip(a["rows"], b["rows"], strict=True)
    ]
    z = paired_delta(shifts)
    if z["sum"] <= 0 or z["better"] <= z["worse"]:
        raise ValueError("Single practice point did not earn continued assessment")
    packet = dict(
        practice=cards,
        lesson=_hash(lesson.POST),
        before=_hash(stream.TRAINED),
        paired_frozen=z,
        original=_hash(stream.ROOT / "teacher.json.gz"),
        fresh_frozen=[_hash(p) for p in controls],
        rule="Run all 48 next games with the ordinary learning schedule from the exact motor bank after one true seven-return practice game. Compare with the existing uninterrupted ordinary-learning arm from immediately before the practice game. Same future openings, public observations, control method, actual paid updates and independent reactive draw streams. The first 24 have already assessed the frozen extra lesson. The second 24 are outside that examination. Include halves and all 48, plus identical incoming rescues/losses. This tests how the initial practice affects later adaptation. It does not separate newly added from displaced motor memory; TT153 handles that on its own fixed comparison.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != packet:
        raise ValueError("Changed continuation")
    _write(PLAN, packet)


def run(a):
    d = _read(PLAN)
    if d["lesson"] != _hash(lesson.POST):
        raise ValueError("Changed extra practice")
    a.resume = OUT.exists()
    stream.learner.evaluate(a, lesson.POST, PLAN, OUT)


def report():
    design = _read(PLAN)
    paths = [stream.ROOT / "teacher.json.gz", OUT]
    a, b = (_read(p) for p in paths)
    if (
        not a["cards"] == b["cards"] == design["practice"]
        or len(a["rows"]) != 48
        or len(b["rows"]) != 48
    ):
        raise ValueError("Incomplete or changed real comparison")
    for s in (a, b):
        for j, (c, r) in enumerate(zip(s["cards"], s["rows"], strict=True)):
            validate(c, r)
            if j and r["memory"]["before"] != s["rows"][j - 1]["memory"]["after"]:
                raise ValueError("Actor reset between games")
    result = {}
    for name, sl in [
        ("all", slice(None)),
        ("first24", slice(24)),
        ("next24", slice(24, 48)),
    ]:
        u, v = a["rows"][sl], b["rows"][sl]
        cards = a["cards"][sl]
        result[name] = dict(
            before=summarize(cards, u),
            after=summarize(cards, v),
            difference=paired_delta(
                np.array(
                    [
                        y["score"]["learner"] - x["score"]["learner"]
                        for x, y in zip(u, v, strict=True)
                    ]
                )
            ),
            same=matched_subset(u, v),
        )
    _write(ROOT / "results.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "run", "report"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(deck="practice", mode="live", n=48, cap=240)
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "run":
        run(a)
    else:
        report()
