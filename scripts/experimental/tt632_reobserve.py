"""Physical test for TT631's stronger from-scratch motor prediction on the current packet."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import tt631_conditioned_motion as M, tt612_overlap as comparison
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt632_reobserve")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"refresh.npz"
J = M.J
A,S = J.A,J.S
ROLES = ("commit","refresh")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = M.check()
    source = _read(M.ROOT/"summary.json")
    assert source["stats"]["fresh"]["rmse"]<source["stats"]["committed"]["rmse"]
    cases = comparison.check()["cases"]
    assert len(cases)==24
    held = {c["id"] for c in cases}
    keys,targets,earlier = [],[],[]
    for f in map(Path,p["files"]):
        src = _read(f)
        assert src["id"] not in held
        r = src["record"]
        obs = r["public_demonstration"]
        for d in r["placements"]["delivered"]:
            if not d["near_contact"] or not d["far_contact"] or not d["near_landed"]:
                continue
            ticks = [v["tick"] for v in r["searches"] if d["far_contact"]["step"]<=v["tick"]<d["near_contact"]["step"]]
            if not ticks:
                continue
            t = ticks[0]+10
            row = obs[t]
            if row["x"] is None or row["x"][4]>=-.85 or t+10>=len(obs):
                continue
            keys.append(J.key(row["x"],row["q"],row["ref"],obs[t-1]["q"]))
            targets.append(np.array([a["ref"][:5] for a in obs[t+1:t+11]])-row["q"][:5])
            earlier.append(src["id"])
    assert len(keys)==source["n"]
    np.savez_compressed(MODEL,x=keys,y=targets,source=earlier)
    files = [Path(__file__),Path(J.__file__),J.MODEL,MODEL,comparison.PLAN,M.PLAN,M.ROOT/"summary.json"]
    out = dict(cases=cases,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
               method="Every TT595 opening from TT612. Use TT630 prior-only direct movement at cue+5, no residual "
                      "or online additions. For refresh, replace remaining ten reference predictions at +10 from "
                      "the latest camera, joint and tracking observations. Require first ten commands identical. "
                      "Stop the intervention on visible exit or after 20, hand back to ordinary TT553. Run through "
                      "the following offer or natural terminal result. Historical opening diagnostic only.",
               gate="Require >=21 legal openings of 24, at most one prior success lost vs TT553, at least two "
                    "more paid openings than commit, no reduction in following returns vs commit or stock. "
                    "Compare prior TT612 opening count as well, not eligible as a fresh assessment.")
    _write(PLAN,out)


class Actor(J.Direct):
    def __init__(self,first,second,refresh):
        self.prior,self.second = first,second
        self.refresh = refresh
        self.i = 0
        self.y = None
        self.history = []

    def __call__(self,unused,x,q,ref,stride,lo,hi,u,prev):
        i = self.i
        self.i += 1
        if x is None or x[4]>=-.85 or not 5<=i<20:
            return u
        if i==5 or (i==10 and self.refresh):
            model = self.prior if i==5 else self.second
            k = J.key(x,q,ref,prev)
            self.y = q[:5]+model.predict(k).reshape(-1,5)
            self.start = i
            self.history.append(dict(i=i,key=k.tolist(),targets=self.y.tolist()))
        if self.y is None:
            return u
        target = np.clip(self.y[i-self.start],lo[:5],hi[:5])
        out = u.copy()
        out[:5] = .5*(u[:5]+np.clip((target-ref[:5])/stride[:5],-.8,.8))
        return out


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p["pins"].items())
    comparison.check()
    M.check()
    return p


def run(part):
    p = check()
    with np.load(J.MODEL) as d,np.load(MODEL) as b:
        first,second = J.Prior(d["x"],d["y"]),J.Prior(b["x"],b["y"])
    S.C.worker([part])
    for c in p["cases"][part::3]:
        f = ROOT/f'{c["id"]}.json'
        if f.exists():
            assert _read(f)["protocol"]==_hash(PLAN)
            continue
        old = _read(comparison.ROOT/f'{c["id"]}-stock.json.gz')
        start = process_time()
        with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
            s = A.snapshot(c)
            assert s["cut"]==old["cut"]
            results = {}
            for role in ROLES:
                actor = Actor(first,second,role=="refresh")
                with patch.object(A.skill,"direct",actor):
                    r = A.branch(c,"student",None,{"student":None},s)
                assert r["scorable"] and r["target"]["incoming"]==c["arrival"]
                assert r["actual_suffix"][:5]==old["actual_suffix"][:5]
                assert [e["i"] for e in actor.history]==([5,10] if role=="refresh" else [5])
                if role=="commit":
                    prefix = r["actual_suffix"][:10]
                else:
                    assert prefix==r["actual_suffix"][:10]
                branch = ROOT/f'{c["id"]}-{role}.json.gz'
                _write(branch,dict(r,protocol=_hash(PLAN),role=role,forecasts=actor.history))
                results[role] = dict(r["target"],sha256=_hash(branch))
        _write(f,dict(protocol=_hash(PLAN),source=old["target"],roles=results,cpu=process_time()-start))
        print(c["id"],int(old["target"]["legal"]),[int(v["legal"]) for v in results.values()],flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2"])
    arg = ap.parse_args().mode
    design() if arg=="design" else run(int(arg))
