"""Test learned context against the same practice-rate coin, with no context preference."""
import argparse
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import tt534_independent as exam
from .tt4_transfer_trial import _hash, _read, _write

ROOT = exam.ROOT / "rate-control"
PLAN = ROOT / "protocol.json"
SEED = 534113


def seal():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        p = _read(PLAN)
        if any(_hash(Path(k)) != v for k,v in p["pins"].items()):
            raise ValueError("Frozen control changed")
        return p
    src = exam.visual.learned
    mode = _read(src.MODEL)["selected_context"]
    counts = [0,0]
    for f in sorted(src.ROOT.glob("practice-*-random.json.gz")):
        for point in _read(f)["points"]:
            for window in point["windows"]:
                counts[window["context"]]+=1
    if sum(counts)!=67:
        raise ValueError("Expected every actual practice opportunity")
    pins=(Path(__file__),exam.PLAN,exam.visual.PLAN,src.MODEL,src.ROOT/"practice-effects.json")
    p=dict(training_context_counts=counts, chance=counts[mode]/sum(counts),seed=SEED,
           pins={str(f):_hash(f) for f in pins},
           decision="Outcome-blind stochastic pulse on the same alternating optically recognized approaches. "
                    "Probability equals selected-context frequency on randomized practice. Individual game "
                    "scores from the independently registered TT534 roster unavailable at control design. "
                    "Compare complete-game and activation rates. Actual activation fractions can differ as "
                    "trajectories diverge. Seeds indexed by assigned stream for reproducibility only; the "
                    "actor receives a private random generator, camera and encoders.")
    _write(PLAN,p)
    return p


def player_class(rng,chance):
    class Control(exam.visual.COURT.live.Repeat, exam.visual.COURT.live.separated.Player):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.ordinal = -1
            self.amount_at_ordinal = 0.

        @property
        def DOSE(self):
            n = len(self.starts)
            if self.ordinal!=n:
                self.ordinal = n
                self.amount_at_ordinal = .04 if n%2==1 and rng.random()<chance else 0.
            return self.amount_at_ordinal
    return Control


def play(core):
    spec=seal()
    p=exam.seal()
    court=exam.visual.COURT
    court.T.C.worker((core,))
    with patch.object(court,"ROOT",ROOT),patch.object(court,"PLAN",PLAN):
        for i in range(len(p["assessment"])):
            dest=ROOT/f"streak-{i:02d}-shadow.json.gz"
            if dest.exists():
                old=_read(dest)
                if old.get("complete") and old["plan_sha256"]==_hash(PLAN):
                    court.MATCH.verify_stream(old,p,i)
                    continue
                raise ValueError("Resume an interrupted stochastic point using its original seed sequence")
            rng=np.random.default_rng([SEED,i])
            with patch.object(court.live,"Shadow", player_class(rng,spec["chance"])):
                court.play_stream(p,i,"shadow")


def report():
    p=exam.seal()
    study=_read(exam.ROOT/"results.json")
    rows=[]
    for previous in study["rows"]:
        i=previous["index"]
        row=previous.copy()
        for role,d in (("blind",ROOT),("visual",exam.ROOT)):
            t=_read(d/f"streak-{i:02d}-shadow.json.gz")
            exam.visual.COURT.MATCH.verify_stream(t,p,i)
            if not t["complete"]:raise ValueError("Missing held stream")
            starts=[s for q in t["points"] for s in q["starts"]]
            row[role]=t["returns"]
            row[role+"_changes"]=sum(s["amount"]==.04 for s in starts)
            row[role+"_opportunities"]=sum(len(q["starts"])//2 for q in t["points"])
        rows.append(row)
    stats={}
    for label in ("stock","visual","blind"):
        x=[r[label] for r in rows]
        stats[label]=dict(n=len(x),total=sum(x),median=median(x),zeros=x.count(0),best=max(x),
                          at_least_five=sum(k>=5 for k in x),at_least_ten=sum(k>=10 for k in x))
    _write(ROOT/"results.json",dict(protocol=_hash(PLAN),rows=rows,summary=stats))
    print(stats)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("seal","play","report"))
    ap.add_argument("--core",type=int,default=0)
    args=ap.parse_args()
    if args.stage=="seal":seal()
    elif args.stage=="play":play(args.core)
    else:report()
