"""Desk 11. Test the physical inputs to the table motor correction, offline."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_residual import Residual
from scripts.continual.bounce_follow import Follow
from scripts.continual.bounce_stroke import refresh_camera
from .equilibrium_score import CHANGED, LOADS, TRANSFER, panel
from .plate_score import RELEASE
from .stroke_score import BUDGETS, Snapshot, Delivered

DEV = dict(prior="pan",relative="pan",scale="pan",measured="pan",fresh="pan",frozen="pan_frozen")
CHECK = dict(prior="pan",relative="pan",fresh="pan",frozen="pan_frozen",broken="pan",
             cold="pan_cold",reset="reset",hold="hold")
FOLLOW = dict(prior="pan",relative="pan",fresh="pan",frozen="pan_frozen",plain="pan_frozen",
              broken="pan",cold="pan_cold",reset="reset",hold="hold")
TIMING = dict(prior="pan",relative="pan",short="pan",late="pan",adaptive="pan",plain="pan_frozen")
RECHECK = dict(FOLLOW,carry="pan",local="pan")


def camera(key,weight):
    if refresh_camera(weight):
        return partial(Snapshot,budget=BUDGETS["native"])
    return partial(Delivered,budget=(20,12))


def prepare(t,key,*,timing=False,recheck=False,conditional=False):
    t.start_stroke()
    learner = t.drop.learner
    if key=="broken":
        learner.broken = True
    if recheck:
        if key in ("relative","broken","fresh"):
            t.follow_rise(recheck=None if conditional else True)
            return
        if key=="local":
            learner.recheck()
            return
    if timing and key not in ("prior","plain"):
        ticks = dict(short=2.,late=-2.,adaptive=4.-2.*t.pitch_weight).get(key,4.)
        Follow(t.drop.player,t.samples,ticks)
    if not timing and key in ("relative","scale","measured","broken"):
        Residual(t.drop.player,learner,t.home,measured=key!="scale",scale=key!="measured")


def record(trial,key,result):
    # Only simulated target traces. No attempt feedback enters the next
    # controller except through its own completed fit and pitch response.
    result["targets"] = [[round(1000*(x["sampled"]-RELEASE)),
                          *np.rint(4095*(x["issued"][:5]-trial.home)/(2*np.pi)).astype(int).tolist()]
                         for x in trial.session.log if trial.active is not None
                         and x["sampled"]>=trial.active]
    if hasattr(trial.drop.learner,"weights"):
        result["weights"] = trial.drop.learner.weights().round(5).tolist()


def divergence(a,b):
    """First differing issued target on a shared command clock, in ms."""
    first = {t:v for t,*v in a["targets"]}
    second = {t:v for t,*v in b["targets"]}
    for t in sorted(first.keys() | second.keys()):
        if first.get(t,[0]*5)!=second.get(t,[0]*5):
            return t
    return None


def evaluate(first,count,*,transfer=False,initial=None,roles=DEV,timing=False,recheck=False,
             slow=False,conditional=False):
    recheck = recheck or conditional
    timing = timing or recheck
    profiles = None
    if slow:
        profiles = (dict(wrist=TRANSFER["wrist"],weak=CHANGED["weak"]) if transfer else
                    dict(wrist=LOADS["wrist"],partial=LOADS["partial"]))
    data = panel(first,count,transfer=transfer,initial=initial,roles=roles,trim_only=True,
                 camera_factories=camera,stroke=partial(prepare,timing=timing,recheck=recheck,
                                                        conditional=conditional),
                 record=record,profiles=profiles)
    data["slow"] = slow
    data["timing"] = timing
    data["recheck"] = recheck
    data["conditional"] = conditional
    rows = [r for c in data["cases"].values() for r in c["rows"]]
    for k,s in data["summary"].items():
        second = [r[k]["hits"][1] for r in rows if len(r[k]["hits"])>1]
        s["second_tilt"] = round(float(np.median([h["tilt"] for h in second])),2) if second else None
        if "frozen" in roles and k!="frozen":
            changes = [(divergence(r[k],r["frozen"]),r["frozen"]["hits"]) for r in rows]
            moments = [t for t,hits in changes if t is not None]
            s.update(changed=len(moments),before_first=sum(t is not None and bool(hits)
                     and t<hits[0]["ms"] for t,hits in changes),
                     first_change_ms=float(np.median(moments)) if moments else None)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first",type=int,default=98800)
    parser.add_argument("--count",type=int,default=4)
    parser.add_argument("--transfer",action="store_true")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--timing",action="store_true")
    parser.add_argument("--recheck",action="store_true")
    parser.add_argument("--conditional",action="store_true",
                        help="Advance after a rise and recheck only on responsive drives")
    parser.add_argument("--slow",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.count<=0:
        parser.error("count must be positive")
    roles = (FOLLOW if args.check else TIMING) if args.timing else (CHECK if args.check else DEV)
    data = evaluate(args.first,args.count,transfer=args.transfer,
                    roles=FOLLOW if args.conditional else RECHECK if args.recheck else roles,
                    timing=args.timing,recheck=args.recheck,conditional=args.conditional,
                    slow=args.slow)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(data,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
