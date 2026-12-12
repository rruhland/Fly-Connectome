"""Sequential kernel regression of earned early motor reference trajectories."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt634_report as study, tt629_joint_projection as J
from .tt4_transfer_trial import _read, _write, _hash

T = study.T
A,S = T.A,T.S
ROOT = Path("artifacts/tt635_earned_preparation")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"early.npz"
ROLES = ("paired","base","imitate")
N = 10


def preference(row,role):
    if role=="paired":
        return row["advantage"]>0
    if role=="base":
        return row["guide"][0]>row["stock"][0]
    if role=="imitate":
        return True
    raise KeyError(role)


class Memory:
    """One regularized kernel least squares update per pair of physical attempts."""
    def __init__(self):
        self.keys = []
        self.inverse = np.zeros((0,0))
        self.weights = np.zeros((0,N*5))

    def teach(self,k,delta):
        cross = J.kernel(k[None],np.asarray(self.keys))[0] if self.keys else np.empty(0)
        v = self.inverse@cross
        scale = 1+J.RIDGE-v@cross
        assert scale>=J.RIDGE-1.e-10
        error = delta-cross@self.weights
        g = np.r_[-v,1.]
        self.weights = np.vstack([self.weights,np.zeros_like(delta)])+np.outer(g,error)/scale
        self.inverse = np.pad(self.inverse,(0,1))+np.outer(g,g)/scale
        self.keys.append(k)


def prior_examples(files):
    for f in files:
        r = _read(f)["record"]
        o = r["public_demonstration"]
        for d in r["placements"]["delivered"]:
            if not d["near_contact"] or not d["far_contact"] or not d["near_landed"]:
                continue
            t = next((n["tick"] for n in r["searches"]
                      if d["far_contact"]["step"]<=n["tick"]<d["near_contact"]["step"]),None)
            if t is None or t+N>=len(o):
                continue
            s = o[t]
            k = J.key(s["x"],s["q"],s["ref"],o[t-1]["q"])
            target = np.array([b["ref"][:5] for b in o[t+1:t+1+N]])-s["q"][:5]
            yield k,target


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    start = process_time()
    p = T.check()
    summary = T.ROOT/"summary.json"
    results = _read(summary)
    assert results["advance"] and results["protocol"]==_hash(T.PLAN)
    files = list(map(Path,_read(J.representation.SOURCES)["demos"]))
    held = {c["id"] for c in p["held"]}
    assert not held.intersection(c["id"] for c in p["cases"])
    assert not held.intersection(_read(f)["id"] for f in files)
    x,y = map(np.stack,zip(*prior_examples(files)))
    prior = J.Prior(x,y)
    models = {k:Memory() for k in ROLES}
    with np.load(T.forecast.MODEL) as z:
        stride = z["stride"][:5]
    counts = dict.fromkeys(ROLES,0)
    for row in results["rows"]:
        f = T.ROOT/f'trial-{row["i"]:02}.json.gz'
        assert _hash(f)==row["sha256"]
        files.append(f)
        z = _read(f)
        s = z["cut"]
        k = J.key(s["x"],s["q"],s["ref"],s["prev"])
        raw = prior.predict(k)
        for role,memory in models.items():
            guide = preference(row,role)
            counts[role] += int(guide)
            prep = "guide" if guide else "stock"
            u = np.asarray(z["results"][prep]["base"]["commands"])[:N,:5]
            target = np.subtract(s["ref"],s["q"])[:5]+np.cumsum(u*stride,axis=0)
            memory.teach(k,target.ravel()-raw)
    np.savez_compressed(MODEL,x=x,y=y,keys=models["paired"].keys,**{r:m.weights for r,m in models.items()})
    cases = [dict(c,release=c["id"],id=c["parent"]) for c in p["held"]]
    assert len({c["id"] for c in cases})==len(cases)==16
    paths = [Path(__file__),Path(J.__file__),Path(study.__file__),T.PLAN,summary,T.forecast.MODEL,MODEL,*files]
    _write(PLAN,dict(cases=cases,counts=counts,examples=len(x),cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="Demonstrated public movements provide a prior for the first ten reference displacements. "
               "After each practice comparison, add a kernel least squares correction toward the demonstrated "
               "movement if it improved the count of actual direct finishes. Otherwise teach the original. "
               "Compare with credit for TT553 finish alone or unconditional imitation. Use half live TT553 "
               "tracking throughout the ten commands and hand back. Freeze on TT634 held approaches. "
               "Parent assignment identifies each case. Release identifies the measured outgoing start.",
        gate=_read(T.PLAN)["gate"]))
    print(len(x),counts,flush=True)


class Actor(J.Direct):
    def __call__(self,unused,x,q,ref,stride,lo,hi,u,prev):
        i = self.i
        self.i += 1
        if i==0:
            k = J.key(x,q,ref,prev)
            estimate = self.prior.predict(k)+J.kernel(k[None],self.keys)[0]@self.beta
            self.y = q[:5]+estimate.reshape(N,5)
        if i>=N or x is None or x[4]>=-.85:
            return u
        v = u.copy()
        target = np.clip(self.y[i],lo[:5],hi[:5])
        v[:5] = .5*(u[:5]+np.clip((target-ref[:5])/stride[:5],-.8,.8))
        return v


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    T.check()
    return p


def run(part):
    p = check()
    with np.load(MODEL) as z:
        data = dict(z)
    S.C.worker([part])
    for c in p["cases"][part::4]:
        with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
            s = A.snapshot(c)
            assert s["card"]["id"]==c["release"]
            for role in ROLES:
                f = ROOT/f'{c["id"]}-{role}.json.gz'
                if f.exists():
                    assert _read(f)["protocol"]==_hash(PLAN)
                    continue
                actor = Actor(data,role)
                with patch.object(A.skill,"direct",actor):
                    r = A.branch(c,role,None,{role:None},s)
                assert r["scorable"] and r["target"]["incoming"]==c["arrival"]
                _write(f,dict(r,forecast=actor.y.tolist(),prefix_s=s["prefix_s"],protocol=_hash(PLAN)))
                print(c["id"],role,r["target"]["legal"],flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))
