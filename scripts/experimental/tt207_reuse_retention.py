"""Test whether the net skill earned with reuse feedback persists on new opponent streams."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt198_reused_motion_credit as trial
from .tt4_transfer_trial import _hash, _read, _write
from .tt31_curriculum import card
from .tt111_course_report import summarize

ROOT = Path("artifacts/tt207_reuse_retention")
PLAN = ROOT / "protocol.json"
SOURCES = {"ordinary": trial.course.ROOT / "live-24.json.gz", "reuse": trial.ROOT / "live.json.gz"}
CACHE = trial.ROOT / "earned-reuse.json"


def seal():
    if not _read(trial.ROOT / "verified-rescues.json")["confirmed_answered_rescue"]:
        raise ValueError("No matched rescue to confirm")
    prior = _read(trial.course.PLAN)
    orig = prior["assessment"]
    if set(c["id"] for c in orig) & {c["id"] for c in prior["practice"]}:
        raise ValueError("A case is trained")
    rng = np.random.default_rng(207291126)
    cards = []
    for i in rng.permutation(len(orig)):
        old = orig[i]
        seed = int(rng.integers(1, 2**30))
        entry = card(old["id"], old["mode"], old["index"], seed)
        cards.append(dict(old, **entry, reply_seed=int(rng.integers(1, 2**30))))
    plan = dict(assessment=cards, sources={k:_hash(p) for k,p in SOURCES.items()}, reuse=_hash(CACHE),
                rule=(
                    "Test the ordinary and reuse-skilled learners after the first 24 actual online games. "
                    "Freeze exactly their attained motor banks and the reuse learner's confirmed use table. "
                    "Play all 24 original measured test releases remaining disjoint from the later 96-game course. "
                    "Randomize the order and draw completely fresh opening and later broad streams independently "
                    "of past results. Neither arm updates during this retention exam. Report both players, all "
                    "openers and matched opportunities, and per-release paired gains. These releases have been "
                    "assessed with other draws and policies. If both 12-game halves improve and median and "
                    "the number reaching 15 do not fall, train the attained reuse learner on a substantially "
                    "longer prospective ordinary stream. A separate TT204 live same-bank comparison tests "
                    "whether shuffling the associations harms learning. Neither comparison substitutes for the other."
                ))
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Changed held assignment")
    _write(PLAN,plan)


def run(a):
    plan = _read(PLAN)
    src = SOURCES[a.stage]
    if _hash(src) != plan["sources"][a.stage] or _hash(CACHE) != plan["reuse"]:
        raise ValueError("Attained checkpoint changed")
    out = ROOT / (a.stage + ".json.gz")
    a.resume = out.exists()
    if a.stage == "ordinary":
        actor = trial.ContinuePlayer
    else:
        prior = _read(CACHE)
        def actor(*args, **kwargs):
            return trial.Player(*args, prior_examples=prior, **kwargs)
    learner = trial.course.campaign.stream.learner
    with patch.object(learner.season,"Player",actor):
        learner.evaluate(a,src,PLAN,out)


def report():
    cards = _read(PLAN)["assessment"]
    rows = {k:trial.course.rows(ROOT/(k+".json.gz"),cards,True) for k in SOURCES}
    for mode, group in rows.items():
        if group[0]["memory"]["before"] != _read(SOURCES[mode])["rows"][-1]["memory"]["after"] or trial.examples(group):
            raise ValueError("Exam changed an attained bank or recorded a new label")
    metrics = {k:summarize(cards,v) for k,v in rows.items()}
    blocks = [{k:sum(r["score"]["learner"] for r in v[i:i+12]) for k,v in rows.items()} for i in (0,12)]
    improved = (all(b["reuse"]>b["ordinary"] for b in blocks)
                and metrics["reuse"]["median"]>=metrics["ordinary"]["median"]
                and metrics["reuse"]["at_least_15"]>=metrics["ordinary"]["at_least_15"])
    _write(ROOT/"results.json",dict(groups=metrics,blocks=blocks,
           pairs=trial.course.campaign.compare(cards,rows["ordinary"],rows["reuse"]),improved=improved))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("seal","ordinary","reuse","report"))
    p.add_argument("--feeds",type=Path,default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(n=24,cap=240,mode="frozen",deck="assessment")
    a=p.parse_args()
    if a.stage=="seal":
        seal()
    elif a.stage=="report":
        report()
    else:
        run(a)
