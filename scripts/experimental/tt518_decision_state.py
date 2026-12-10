"""Distill changes against joint evidence known before the teacher chose its movement."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import tt503_factored_servo as stock
from . import tt506_onset_memory as prior
from . import tt514_flight_margin as court
from . import tt510_court_runtime as runtime
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT=Path("artifacts/tt518_decision_state")
PLAN=ROOT/"protocol.json"


def seal():
    ROOT.mkdir(exist_ok=True)
    spec=dict(target=_hash(stock.WEIGHTS),bank=_hash(stock.base.ROOT/"residual.npz"),
              cohort=_hash(prior.PLAN),runner=_hash(Path(__file__)),court=_hash(Path(court.__file__)),
              method="Unchanged TT503 phases, targets, estimator and duty. At ages 1–4 use latest live "
                     "optics and the most recent decision-onset encoder, actuator reference and baseline "
                     "target components in the residual readout. Both retrieval and regression use this "
                     "same 27-dimensional key. Actual live encoder and actuator reference still determine "
                     "the cheap feedback and issued command. Age zero and all nonopportunity clocks unchanged. "
                     "No planned sequence, future measurement, model search or selected action stored. "
                     "Compare all 12 TT506 full streaks and its six old retention routes, with the original "
                     "and previous onset-plus-current variant. All are reused and cannot qualify the milestone.")
    if PLAN.exists() and _read(PLAN)!=spec:raise ValueError("Sealed course differs")
    _write(PLAN,spec)


class DecisionState:
    def __init__(self):
        self.body=None

    def key(self,key,age):
        if age==0:
            self.body=key[7:].copy()
        if age>0:
            if self.body is None:
                raise ValueError("Missing causal decision")
            return np.concatenate((key[:7],self.body))
        if age<0:self.body=None
        return key


@lru_cache(maxsize=1)
def heads():
    with np.load(stock.base.ROOT/"residual.npz") as bank, np.load(stock.WEIGHTS) as correction:
        keys=bank["keys"].astype(float)
        ages=correction["ages"]
        targets=correction["targets"].astype(float)
    state=DecisionState()
    for t,age in enumerate(ages):
        if age>=0:keys[t]=state.key(keys[t],age)
    out={}
    for age in range(5):
        k=keys[ages==age]
        out[age]=cKDTree(k),k,targets[ages==age]
    return out


class Player(stock.Player):
    def __init__(self,role):
        super().__init__(role)
        self.heads=heads()
        self.decision=DecisionState()

    def command(self,x,q,ref,stride,lo,hi):
        raw=self.observed.base(x,q)
        key=self.observed.key(x,q,ref,raw)
        target,age,_=self.prior.observe(x,q,raw)
        mixed=self.decision.key(key,age)
        if age>=0:
            self.tree,self.keys,self.targets=self.heads[age]
            target[:5]+=self.adjustment(mixed)
        self.calls+=1
        return np.clip((np.clip(target,lo,hi)-ref)/stride,-.8,.8)


def run(core):
    seal(); cohort=prior.seal(); old=stock.seal()
    with runtime.fast_court():
        stock.base.source.motor.worker([core])
        sentinel=court.play(0,stock.Player,cohort)
        reference=_read(prior.ROOT/"fresh"/"streak-00-phased.json.gz")
        fields=["actions","events","placements","opening_count","closing_count"]
        if len(sentinel["points"])!=len(reference["points"]) or any(
                digest_json(a[k])!=digest_json(b[k]) for a,b in zip(sentinel["points"],reference["points"])
                for k in fields):raise ValueError("Court failed reference")
        result={}
        for scope,indices,plan in [("fresh",range(12),cohort),("retention",[z["index"] for z in cohort["retention"]],old)]:
            rows=[]
            for i in indices:
                path=ROOT/f"{scope}-{i:02d}.json.gz"
                if path.exists():
                    r=_read(path)
                    if r["protocol"]!=_hash(PLAN):raise ValueError("Stale arm")
                    court.match.verify_stream(r,plan,i)
                else:
                    r=court.play(i,Player,plan);r["protocol"]=_hash(PLAN);_write(path,r)
                refdir=prior.ROOT/"fresh" if scope=="fresh" else stock.ROOT
                a=_read(refdir/f"streak-{i:02d}-phased.json.gz")["returns"]
                m=_read(prior.ROOT/scope/f"streak-{i:02d}-memory.json.gz")["returns"]
                rows.append([i,a,m,r["returns"]]);print(scope,rows[-1],flush=True)
            result[scope]=rows
            _write(ROOT/"results.json",result)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--core",type=int,default=4)
    run(parser.parse_args().core)
