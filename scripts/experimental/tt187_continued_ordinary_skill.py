"""Keep learning from the 48-game motor bank through 96 more unfiltered physical games."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import tt157_retained_corrections as old
from . import tt168_sustained_adaptation as campaign
from . import tt176_continued_rally_skill as stable
from . import tt180_retained_rally_skill as confirmation
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import summarize
from .tt120_native_continuation import ContinuePlayer

ROOT = Path("artifacts/tt187_continued_ordinary_skill")
PLAN = ROOT / "protocol.json"
START = confirmation.SOURCES["after"]


def seal():
    # Both treatments started 48 games ago from one shared teacher-trained bank.
    a, b = _read(START), _read(stable.SOURCE)
    if (
        a["cards"] != b["cards"]
        or len(a["rows"]) != 48
        or a["rows"][0]["memory"]["before"] != b["rows"][0]["memory"]["before"]
    ):
        raise ValueError("Unmatched prior practice")
    cards = _read(stable.PLAN)["practice"]
    used = {c["id"] for c in cards}
    if used & {c["id"] for c in a["cards"]}:
        raise ValueError("Practice releases repeated across courses")
    assessment, provenance = [], []
    for roster, label in [
        (old.PLAN, "initial_exam"),
        (confirmation.PLAN, "independent_exam"),
    ]:
        for i, c in enumerate(_read(roster)["assessment"]):
            if c["id"] not in used:
                assessment.append(c)
                provenance.append(dict(deck=label, index=i))
    if len(assessment) < 16 or len({c["id"] for c in assessment}) != len(assessment):
        raise ValueError("Insufficient release-disjoint retention comparisons")
    d = dict(
        practice=cards,
        assessment=assessment,
        assessment_origin=provenance,
        start=_hash(START),
        weights=_hash(START.with_suffix("").with_suffix(".npz")),
        companion_start=_hash(stable.SOURCE),
        previous=_hash(old.ROOT / "results.json"),
        confirmation=_hash(confirmation.PLAN),
        rule="Start only after the original and 48-game trained bank finish TT180 and the trained bank passes its two-block return and long-rally retention criterion. Continue the exact 48-game ordinary learner with unrestricted immediate earned updates for 96 genuine uniformly randomized complete points. The existing TT176 learner underwent the same first 48 assigned practice games and then the same 96, with deferred access to motor updates after the third own return. Compare all outcomes on both complete lifelong courses. A separate frozen copy of the ordinary 48-game bank plays the first 16 new starts to isolate further online plasticity. Freeze the final attained state for every prior exam release absent from all 96 new practice games, retaining its original draws. Compare on each surviving release with the original held before-practice and 48-game banks. All conditions run on the original centered physical body, optical model, nominal control and full reactive random opponent.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != d:
        raise ValueError("Changed coupled course or retention cases")
    _write(PLAN, d)


def run(a):
    if not _read(confirmation.ROOT / "results.json")["improved"]:
        return
    d = _read(PLAN)
    if (
        _hash(START) != d["start"]
        or _hash(START.with_suffix("").with_suffix(".npz")) != d["weights"]
    ):
        raise ValueError("Wrong retained source")
    a.deck = "assessment" if a.stage == "exam" else "practice"
    a.mode = "live" if a.stage == "live" else "frozen"
    a.n = 16 if a.stage == "frozen" else len(d[a.deck])
    out = ROOT / (a.stage + ".json.gz")
    a.resume = out.exists()
    src = ROOT / "live.json.gz" if a.stage == "exam" else START
    if a.stage == "exam" and len(_read(src)["rows"]) != 96:
        raise ValueError("Acquisition incomplete")
    with patch.object(campaign.stream.learner.season, "Player", ContinuePlayer):
        campaign.stream.learner.evaluate(a, src, PLAN, out)


def rows(file, cards, frozen):
    d = _read(file)
    if d["cards"] != cards or len(d["rows"]) != len(cards):
        raise ValueError("Incomplete or different roster")
    previous = d["rows"][0]["memory"]["before"]
    for r in d["rows"]:
        mem = r["memory"]
        if mem["before"] != previous or frozen and previous != mem["after"]:
            raise ValueError("Interrupted motor memory")
        previous = mem["after"]
    return d["rows"]


def report():
    plan = _read(PLAN)
    cards = plan["practice"]
    held = plan["assessment"]
    live = rows(ROOT / "live.json.gz", cards, False)
    frozen = rows(ROOT / "frozen.json.gz", cards[:16], True)
    if live[0]["memory"]["before"] != frozen[0]["memory"]["before"]:
        raise ValueError("Nonmatching ordinary and frozen starts")
    result = dict(
        live=summarize(cards, live),
        blocks=[
            summarize(cards[i : i + 32], live[i : i + 32]) for i in range(0, 96, 32)
        ],
        early_active=summarize(cards[:16], live[:16]),
        early_frozen=summarize(cards[:16], frozen),
        online_effect=campaign.compare(cards[:16], frozen, live[:16]),
        milestones=campaign.exposure_curve(live),
    )
    companion = stable.ROOT / "stable.json.gz"
    if companion.exists() and len(_read(companion)["rows"]) == 96:
        other = rows(companion, cards, False)
        result["stage_stable"] = summarize(cards, other)
        result["stable_to_ordinary"] = campaign.compare(cards, other, live)
    after = rows(ROOT / "exam.json.gz", held, True)
    source_exam = {
        "initial_exam": (old.BASE, old.ROOT / "ordinary48.json.gz"),
        "independent_exam": (
            confirmation.ROOT / "before.json.gz",
            confirmation.ROOT / "after.json.gz",
        ),
    }
    docs = {k: [_read(f) for f in paths] for k, paths in source_exam.items()}
    earlier = [[], []]
    for c, where in zip(held, plan["assessment_origin"], strict=True):
        for group, d in zip(earlier, docs[where["deck"]], strict=True):
            i = where["index"]
            if d["cards"][i] != c:
                raise ValueError("Changed surviving held game")
            group.append(d["rows"][i])
    result["retained"] = {
        k: summarize(held, v)
        for k, v in zip(
            ("initial", "after48", "after144"), [*earlier, after], strict=True
        )
    }
    result["after48_to_after144"] = campaign.compare(held, earlier[1], after)
    _write(ROOT / "results.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "live", "frozen", "exam", "report"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(cap=240)
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "report":
        report()
    else:
        run(a)
