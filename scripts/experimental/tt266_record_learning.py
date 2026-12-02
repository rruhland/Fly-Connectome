"""Freeze the exact entrance bank of the online 120-return point and play its same draws."""
import argparse
from pathlib import Path
from unittest.mock import patch

from . import tt257_bound_games as core, tt256_reachable_opponent as far
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt37_joint_report import replay_case
from . import tt37_joint_report

ROOT=Path("artifacts/tt266_record_learning")
SOURCE=core.ROOT/"game-entrances"/"after-08.json.gz"
LIVE=core.GAMES/"practice.json.gz"
PLAN=ROOT/"protocol.json"


def frozen():
    ROOT.mkdir(parents=True,exist_ok=True)
    d=_read(SOURCE)
    live=_read(LIVE)
    i=len(d["rows"])
    card,row=live["cards"][i],live["rows"][i]
    if (i!=8 or card["id"]!=12257 or d["rows"][-1]["memory"]["after"]!=row["memory"]["before"]
        or d["checkpoint_sha256"]!=_hash(core.stock.weights(SOURCE))):
        raise ValueError("Wrong pre-game motor memory")
    p=dict(assessment=[card],entrance=_hash(SOURCE),bank=d["checkpoint_sha256"],
           live_actions=digest_json(row["actions"]),live_events=digest_json(row["events"]),
           design="Retrospective mechanism test after observing game nine cross 100. Same entering bank, "
                  "release, opponent RNG and actor. Disable only online reward updates. A different final "
                  "rally length can involve changed later physical balls. Count gains/losses on identical incoming "
                  "balls separately. This record-selected comparison cannot estimate average learning.")
    if PLAN.exists() and p!=_read(PLAN):
        raise ValueError("Probe changed")
    _write(PLAN,p)
    out=ROOT/"frozen.json.gz"
    args=argparse.Namespace(n=1,mode="frozen",deck="assessment",feeds=core.game.FEEDS,cap=240,resume=out.exists())
    with patch.object(core.game,"full",far):
        core.game.evaluate(args,SOURCE,PLAN,out)
    control=_read(out)["rows"][0]
    if control["memory"]["before"]!=row["memory"]["before"] or control["memory"]["after"]!=control["memory"]["before"]:
        raise ValueError("Frozen control started elsewhere or learned")
    first=next((j for j,(x,y) in enumerate(zip(row["actions"],control["actions"])) if x!=y),None)
    physical=core.previous.bridge.compare([control],[row],core.previous.bridge.footprint()[0])
    results=dict(live=row["score"],frozen=control["score"],first_different_command=first,matched=physical,
                 live_before=row["memory"]["before"],live_after=row["memory"]["after"])
    if first is not None:
        t=first/60
        results["real_arm_returns_before_first_difference"]=sum(
            e["kind"]=="legal_return" and e.get("side")==1 and e["time"]<=t for e in row["events"])
    _write(ROOT/"results.json",results)


def verify():
    d=_read(LIVE)
    card,row=d["cards"][8],d["rows"][8]
    if card["id"]!=12257 or row["score"]["learner"]!=120:
        raise ValueError("Record point changed")
    with patch.object(tt37_joint_report,"arena",far.arena):
        proof=replay_case(d["ready"],"random",card,row)
    if proof["own"]!=120 or proof["launches"]!=1 or proof["clearance"]["penetration_samples"]:
        raise ValueError("Full action-only witness failed")
    _write(ROOT/"online-record.json",proof)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("frozen","verify"))
    a=parser.parse_args()
    if a.stage=="frozen":
        frozen()
    else:
        verify()
