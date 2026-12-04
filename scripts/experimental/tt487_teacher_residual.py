"""Distill the teacher's change to its own learned sensor-to-joint baseline."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt483_local_servo as local
from .tt4_transfer_trial import _hash, _read, _write

source=local.source
ROOT=Path("artifacts/tt487_teacher_residual")
PLAN=ROOT/"protocol.json"


@lru_cache(maxsize=1)
def legacy():
    with np.load(source.MP.BANK) as basis:
        return source.MP.DeepField(basis,"local")


class Observation:
    def __init__(self):
        self.sensor=local.Sensor()
        self.latched=False
        self.home=np.asarray(_read(source.PLAN)["ready"])

    def base(self,x,q):
        if x is not None and x[4]<-.9 and x[1]<-.90:
            self.latched=True
        target=self.home
        if x is not None and (x[4]<-.9 or (self.latched and x[1]<.50)):
            raw,confidence=legacy().get(x,q)
            if raw is not None:
                target=self.home+confidence*(raw-self.home)
        return target

    def key(self,x,q,ref,base):
        return np.r_[self.sensor.observe(x,q,ref),(np.array(base)[:5]-np.array(ref)[:5])/.28]


def seal():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p["pins"].items()):
            raise ValueError("Changed training or inference sources")
        return p
    a=source.direct.lesson.prior.seal(ROOT/"allocation.json",Path(__file__),4871204,7,487)
    panels=_read(source.PLAN)
    cards=[c for width in ("compact","lateral") for c in [s for s in a["assessment"] if s["exposure"]==width][:8]]
    demos=[source.ROOT/"teacher"/f"{i:03d}.json.gz" for i in range(12)]
    pins=[*demos,source.MP.BANK,source.PLAN,Path(__file__),Path(local.partner.__file__),local.PLAN,
          ROOT/"allocation.json",Path("artifacts/tt478_short_footwork/qualification-results.json")]
    p=dict(pins={str(f):_hash(f) for f in pins},demos=[str(f) for f in demos],
           held=cards,source_controls=[panels["assessment"][j] for j in (1,9)],shots={**a["shots"],**panels["shots"]},
           method="Use the original teacher's learned observation-to-reference map unaltered. Distill only the "
           "instantaneous signed difference to its desired joint target from public optical/body observations. "
           "No rollout or future target index at inference. Compare identical raw baseline with this correction, "
           "and independent TT458 in 16 preassigned complete native TT478 points. Include two source checks.")
    _write(PLAN,p)
    return p


def fit():
    plan=seal()
    keys=[];targets=[];parity=[];summary=[]
    for f in plan["demos"]:
        tape=_read(Path(f))["record"]["public_demonstration"]
        observed=Observation()
        verify=Observation()
        active=0
        for t,row in enumerate(tape):
            x=None if row["x"] is None else np.asarray(row["x"])
            q=np.asarray(row["q"]);ref=np.asarray(row["ref"])
            expected=np.asarray(row["base_ref"])
            if t<200:
                err=max(abs(verify.base(x,q)-expected))
                if err>1e-12:raise ValueError(f"Base reconstruction failed at {f}:{t}: {err}")
                parity.append(err)
            keys.append(observed.key(x,q,ref,expected))
            delta=np.array(row["teacher_ref"])[:5]-expected[:5]
            active+=int(np.max(abs(delta))>1e-9)
            targets.append(delta)
        summary.append(dict(source=f,clocks=len(tape),changed_target=active))
    # Quantize training samples to compact storage. The neighborhood solve uses float64.
    np.savez_compressed(ROOT/"residual.npz",keys=np.asarray(keys,dtype=np.float32),targets=np.asarray(targets,dtype=np.float32))
    _write(ROOT/"training.json",dict(rows=summary,base_parity_checks=len(parity),max_base_error=max(parity)))


@lru_cache(maxsize=1)
def bank():
    with np.load(ROOT/"residual.npz") as z:
        keys=z["keys"].astype(float)
        return cKDTree(keys),keys,z["targets"].astype(float)


class Player:
    def __init__(self,role):
        self.observed=Observation()
        self.correct=role=="residual"
        self.cpu=0.
        self.calls=0
        if self.correct:self.tree,self.keys,self.targets=bank()

    def adjustment(self,key):
        dist,near=self.tree.query(key,k=60,eps=.05)
        delta=self.targets[near]
        if not np.any(delta):
            return np.zeros(5)
        if dist[0]<1e-5:return delta[0]
        # Local affine regression on the measured observation, regularized on the
        # local scale so extrapolation to unseen bodies/arrivals stays limited.
        offset=self.keys[near]-key
        weight=1./np.maximum(dist,.05)**2
        weight/=weight.sum()
        center=weight@offset
        mean=weight@delta
        z=offset-center
        gram=z.T@(weight[:,None]*z)
        gram.flat[::len(gram)+1]+=.035
        tangent=np.linalg.solve(gram,z.T@(weight[:,None]*(delta-mean)))
        return np.clip(mean-center@tangent,delta.min(0),delta.max(0))

    def command(self,x,q,ref,stride,lo,hi):
        start=process_time()
        target=self.observed.base(x,q).copy()
        if self.correct:
            key=self.observed.key(x,q,ref,target)
            target[:5]+=self.adjustment(key)
        result=np.clip((np.clip(target,lo,hi)-ref)/stride,-.8,.8)
        self.cpu+=process_time()-start
        self.calls+=1
        return result


def play(core):
    plan=seal()
    source.motor.worker([core])
    for scope in ("source_controls","held"):
        for c in plan[scope]:
            for role in ("direct","raw","residual"):
                path=ROOT/f"{scope}-{c['id']}-{role}.json.gz"
                if path.exists():continue
                with patch.object(source,"far",local.partner):
                    shot=plan["shots"][str(c["id"])]
                    if role=="direct":
                        row=source.run_one((c,shot,"direct"))
                    else:
                        with patch.object(local.court.actor,"Player",Player):
                            row=local.court.native(c,shot,role)
                _write(path,dict(source_plan=_hash(PLAN),card=c,role=role,summary=row["summary"],
                                 events=row["record"]["events"],placements=row["record"]["placements"],
                                 commands=row["record"]["actions"]))
                print(c["id"],role,row["summary"]["legal"],flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("fit","play","report"))
    parser.add_argument("--core",type=int,default=3)
    args=parser.parse_args()
    if args.mode=="fit":fit()
    elif args.mode=="play":play(args.core)
    else:
        from .tt483_score import tally
        plan=seal()
        _write(ROOT/"results.json",{k:tally(ROOT,plan[k],("direct","raw","residual"),k)
                                    for k in ("source_controls","held")})
