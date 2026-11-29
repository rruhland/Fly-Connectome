"""Measure speed and retention of outcome-dependent motor acquisition on a common untrained exam."""

import argparse
from pathlib import Path

from . import tt143_carry_the_teacher as course
from . import tt151_motor_consolidation as credit
from .tt4_transfer_trial import _hash, _read, _write
from .tt80_course_report import matched_subset
from .tt111_course_report import paired_delta, summarize, validate

ROOT = Path("artifacts/tt157_retained_corrections")
PLAN = ROOT / "protocol.json"
CASES = {
    "ordinary12": course.ROOT / "teacher-12.json.gz",
    "surprise12": credit.ROOT / "surprise-12.json.gz",
    "ordinary48": course.ROOT / "teacher.json.gz",
    "surprise48": credit.ROOT / "surprise.json.gz",
}
BASE = course.previous.ROOT / "ordinary-after-search.json.gz"


def seal():
    old = _read(course.PLAN)
    if {c["id"] for c in old["assessment"]} & {c["id"] for c in old["practice"]}:
        raise ValueError("Practice and assessment releases overlap")
    d = dict(
        assessment=old["assessment"],
        practice=old["practice"],
        initial_course=_hash(BASE),
        practice_plan=_hash(credit.PLAN),
        source=_hash(course.TRAINED),
        rule="If after all 48 matched full practice points selective immediate retention improves both mean and median actual returns over immediate unrestricted updating, assess learning after 12 and 48 games. Freeze each exact motor checkpoint on the separate 24 assessment releases. All four evaluations use ordinary search and no extra action selection. Compare to the shared fixed initial result already recorded on this deck, to same-dose ordinary learning, and to the live practice cost. The original assessment deck has informed research direction; changes from baseline are retained performance on familiar benchmark cases, not a blinded new replication.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != d:
        raise ValueError("Changed retained comparison")
    _write(PLAN, d)


def eligible():
    values = _read(credit.ROOT / "initial-results.json")["groups"]
    a, b = values["immediate"], values["surprise"]
    return b["own"] > a["own"] and b["median"] > a["median"]


def run(a):
    if not eligible():
        return
    d = _read(PLAN)
    p = CASES[a.stage]
    m = 12 if a.stage.endswith("12") else 48
    src = _read(p)
    if src["cards"][:m] != d["practice"][:m] or len(src["rows"]) != m:
        raise ValueError("Wrong learning dose")
    a.deck = "assessment"
    a.n = 24
    out = ROOT / (a.stage + ".json.gz")
    a.resume = out.exists()
    course.learner.evaluate(a, p, PLAN, out)


def report():
    if not eligible():
        _write(ROOT / "results.json", dict(eligible=False))
        return
    d = _read(PLAN)
    groups = {}
    summaries = {}
    for name, p in dict(
        initial=BASE, **{k: ROOT / (k + ".json.gz") for k in CASES}
    ).items():
        doc = _read(p)
        if doc["cards"] != d["assessment"] or len(doc["rows"]) != 24:
            raise ValueError("Incomplete or mismatched assessment")
        for c, r in zip(doc["cards"], doc["rows"], strict=True):
            validate(c, r)
            if r["memory"]["before"] != r["memory"]["after"]:
                raise ValueError("Evaluation changed acquired memory")
        groups[name] = doc["rows"]
        summaries[name] = summarize(doc["cards"], doc["rows"])
    pairs = {}
    for a, b in [
        ("initial", "ordinary12"),
        ("initial", "surprise12"),
        ("ordinary12", "surprise12"),
        ("initial", "ordinary48"),
        ("initial", "surprise48"),
        ("ordinary48", "surprise48"),
        ("surprise12", "surprise48"),
    ]:
        u, v = groups[a], groups[b]
        pairs[b + "_vs_" + a] = dict(
            delta=paired_delta(
                [
                    y["score"]["learner"] - x["score"]["learner"]
                    for x, y in zip(u, v, strict=True)
                ]
            ),
            matched=matched_subset(u, v),
        )
    _write(ROOT / "results.json", dict(eligible=True, groups=summaries, pairs=pairs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "report", *CASES))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(mode="frozen", cap=240)
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "report":
        report()
    else:
        run(a)
