"""Calibrate the amplitude and temporal response of the learned direct correction."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree

from . import tt487_teacher_residual as base
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path("artifacts/tt491_motor_filter")
PLAN=ROOT/"protocol.json"
FOLDS=((0,4,8),(1,5,9),(2,6,10),(3,7,11))
RIDGE=.02


def seal():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(s))!=h for s,h in p["pins"].items()):raise ValueError("Changed registered predictor")
        return p
    data=base.seal()
    a=base.source.direct.lesson.prior.seal(ROOT/"allocation.json",Path(__file__),4911204,11,491)
    schedule=[r for width in ("compact","lateral") for r in [c for c in a["assessment"] if c['exposure']==width][:8]]
    p=dict(pins={str(f):_hash(f) for f in (Path(__file__),base.PLAN,base.ROOT/"residual.npz",ROOT/"allocation.json")},
           folds=FOLDS,held=schedule,shots=a["shots"],demos=data["demos"],advance_rms_fraction=.015,
           method="Predict each teacher trajectory with a model that never saw that release. Fit a causal per-joint "
           "filter of the direct correction and its time history. Measure each filter with that release also excluded from "
           "filter fitting. Only a relative reduction >=1.5% in average release-wise active command RMS advances to "
           "full native play. No near trajectory, future camera, native contact signal or short command queue in deployment.")
    _write(PLAN,p)
    return p


class Filter:
    def __init__(self):
        self.last=np.zeros(5)
        self.slow=np.zeros(5)

    def terms(self,now):
        data=np.stack((now,now-self.last,now-self.slow),axis=1)
        self.last=now.copy()
        self.slow=.65*self.slow+.35*now
        return data


def extract():
    p=seal()
    counts=[r["clocks"] for r in _read(base.ROOT/"training.json")["rows"]]
    allkeys,alltargets=base.bank()[1:]
    release=np.repeat(np.arange(len(counts)),counts)
    for group in FOLDS:
        train=~np.isin(release,group)
        actor=base.Player("raw")
        actor.keys=allkeys[train]
        actor.tree=cKDTree(actor.keys)
        actor.targets=alltargets[train]
        for idx in group:
            path=ROOT/f"pred-{idx:02d}.npz"
            if path.exists():continue
            rows=_read(Path(p["demos"][idx]))["record"]["public_demonstration"]
            sensor=base.Observation()
            memory=Filter()
            features=[];true=[];offset=[]
            for r in rows:
                x=None if r["x"] is None else np.array(r["x"])
                q=np.array(r["q"]); ref=np.array(r["ref"]); raw=np.array(r["base_ref"])
                k=sensor.key(x,q,ref,raw)
                features.append(memory.terms(actor.adjustment(k)))
                true.append(np.asarray(r["teacher_ref"])[:5]-raw[:5])
                offset.append(raw[:5]-ref[:5])
            np.savez_compressed(path,terms=np.asarray(features,dtype=np.float32),
                                true=np.asarray(true,dtype=np.float32),offset=np.asarray(offset,dtype=np.float32),
                                ref=np.array([r["ref"][:5] for r in rows],dtype=np.float32),
                                issued=np.array([r["u"][:5] for r in rows],dtype=np.float32))
            print("excluded release",idx,len(rows),flush=True)


def fit(releases,omit):
    mats=[];targets=[]
    for idx,d in enumerate(releases):
        if idx in omit:continue
        # Give independent releases equal weight. High-amplitude target outliers
        # contribute less than their square would in an unweighted regression.
        w=1./(len(d["true"])*(.08+abs(d["true"])))
        mats.append(d["terms"]*np.sqrt(w)[:,:,None])
        targets.append(d["true"]*np.sqrt(w))
    X=np.concatenate(mats);Y=np.concatenate(targets)
    prior=np.array([1.,0.,0.])
    result=[]
    for j in range(5):
        x=np.vstack((X[:,j],np.sqrt(RIDGE)*np.eye(3)))
        y=np.r_[Y[:,j],np.sqrt(RIDGE)*prior]
        coef=lsq_linear(x,y,bounds=([.4,-1.3,-.8],[1.8,1.3,.8])).x
        result.append(coef)
    return np.array(result)


def grade():
    p=seal()
    base.source.motor.worker([3])
    _,_,stride,lo,hi=base.source.motor.WORLD[0][1]
    releases=[]
    for i in range(12):
        with np.load(ROOT/f"pred-{i:02d}.npz") as data:
            releases.append(dict(data))
    scores=[]
    for group in FOLDS:
        coeff=fit(releases,group)
        for i in group:
            d=releases[i]
            active=np.max(np.abs(d["true"]),axis=1)>.015
            residual=d["terms"][:,:,0]
            new=np.einsum("tjk,jk->tj",d["terms"],coeff)
            summary={}
            for name,value in (("base",residual),("filter",new)):
                command=np.clip((np.clip(d["ref"]+d["offset"]+value,lo[:5],hi[:5])-d["ref"])/stride[:5],-.8,.8)
                summary[name]=float(np.mean((command[active]-d["issued"][active])**2)**.5)
            scores.append(dict(idx=i,active=int(sum(active)),**summary))
    baseline=np.mean([s["base"] for s in scores])
    improved=np.mean([s["filter"] for s in scores])
    model=dict(rows=scores,baseline_rms=float(baseline),filter_rms=float(improved),
               fractional_improvement=float(1-improved/baseline),coeff=fit(releases,()).tolist())
    model["advance"]=model["fractional_improvement"]>=p["advance_rms_fraction"]
    _write(ROOT/"model.json",model)
    print(model["fractional_improvement"],model["advance"],flush=True)


class Calibrated(base.Player):
    def __init__(self,name):
        super().__init__("residual")
        self.filter=Filter()
        self.coef=np.asarray(_read(ROOT/"model.json")["coeff"])

    def adjustment(self,key):
        return np.sum(self.filter.terms(super().adjustment(key))*self.coef,axis=1)


def assess():
    p=seal()
    if not _read(ROOT/"model.json")["advance"]:return
    base.source.motor.worker([3])
    for c in p["held"]:
        for role,actor in (("residual",base.Player),("calibrated",Calibrated)):
            f=ROOT/f"held-{c['id']}-{role}.json.gz"
            if f.exists():continue
            with patch.object(base.source,"far",base.local.partner),patch.object(base.local.court.actor,"Player",actor):
                r=base.local.court.native(c,p["shots"][str(c["id"])],role)
            _write(f,dict(card=c,role=role,plan=_hash(PLAN),events=r["record"]["events"],
                          placements=r["record"]["placements"],commands=r["record"]["actions"],summary=r["summary"]))
    from .tt483_score import tally
    _write(ROOT/"transfer.json",tally(ROOT,p["held"],("residual","calibrated"),"held"))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("extract","grade","assess"))
    globals()[parser.parse_args().mode]()
