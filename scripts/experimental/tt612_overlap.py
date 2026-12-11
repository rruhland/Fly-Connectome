"""Overlapping five-tick joint reference forecasts learned from executed strokes without gradients."""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt573_expanded_course as archive, tt607_joint_segments as segments
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt612_overlap")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"forecast.npz"
A = archive.A
H = 5
ROLES = ("stock","current","overlap")


def lessons(r,stride):
    obs = r["public_demonstration"]
    for d in r["placements"]["delivered"]:
        if not d["near_landed"] or not d["near_contact"]:
            continue
        # The original teacher demonstrations supply training labels only.
        start = d["far_contact"]["step"]
        stop = d["near_contact"]["step"]
        for t in range(start,stop):
            row = obs[t]
            x = row["x"]
            if x is None or x[4]>=-.85 or x[1]>-.40 or t+H>=len(obs):
                continue
            key = segments.feature(x,row["q"],row["ref"],obs[t-1]["q"])
            targets = np.array([w["ref"][:5] for w in obs[t+1:t+1+H]])
            # A position target is expressed relative to the observed arm at issue.
            # At deployment each past forecast is restored to absolute coordinates.
            yield key, (targets-row["q"][:5])/stride[:5]


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = sorted(Path("artifacts/tt595_every_receive").glob("live-*-stock.json.gz"))
    cases = [archive.records(f,"tt553")[0] for f in files]
    assert len(cases)==24 and all(c["leg"]==c["point"]==0 for c in cases)
    assert len({c["id"] for c in cases})==24
    held = {c["id"] for c in cases}
    old = _read(Path("artifacts/tt611_component_credit/protocol.json"))
    assert not held.intersection(c["id"] for c in old["practice"]+old["assessment"])
    demos = list(map(Path,_read(segments.stock.PLAN)["demos"]))
    cal = A.receipts.rails.CALIBRATION
    stride = np.asarray(_read(cal)["rows"][0]["record"]["calibration"][0])
    x,y,source = [],[],[]
    start = process_time()
    for f in demos:
        z = _read(f)
        assert z["id"] not in held
        for k,v in lessons(z["record"],stride):
            x.append(k)
            y.append(v)
            source.append(z["id"])
    np.savez_compressed(MODEL,x=x,y=y,source=source,stride=stride)
    paths = [*files,*demos,MODEL,cal,Path(__file__),Path(segments.__file__),Path(A.__file__)]
    p = dict(cases=cases,n=len(x),sources=sorted(set(source)),fit_cpu=process_time()-start,roles=ROLES,
             pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
             method="Public local affine predictor of actual upcoming reference displacements at horizons one to five. "
                    "Recompute at each inward tick. Average all still valid forecasts for the coming reference "
                    "or use only the newest one. Half blend signed rate with TT553 in both cases. "
                    "All 24 archived TT595 stock openings, no new releases or use of assessment labels in training.",
             gate="For an arm to advance require at least four of eight misses repaired, at most one lost of 16 "
                  "prior legal targets and no loss in total next returns. Attribute to overlap only for a strict "
                  "current legal advantage over identical one-step readout.")
    _write(PLAN,p)
    print(len(x),len(set(source)),p["fit_cpu"],flush=True)


class Forecast:
    def __init__(self,data):
        self.x = data["x"]
        self.y = data["y"].reshape(len(self.x),-1)
        self.tree = cKDTree(self.x)
        self.stride = data["stride"]

    def query(self,key):
        d,ids = self.tree.query(key,k=80)
        z = np.column_stack([np.ones(len(ids)),self.x[ids]-key])
        w = 1./np.maximum(d,.12)**2
        weighted = z.T*(w/w.sum())
        reg = np.diag(np.r_[0.,np.full(len(key),.025)])
        return np.linalg.solve(weighted@z+reg,weighted@self.y[ids])[0].reshape(H,5)


class Control:
    def __init__(self,model,overlap):
        self.t = 0
        self.window = deque(maxlen=H)
        self.model = model
        self.overlap = overlap
        self.forecasts = []

    def __call__(self,unused,x,q,ref,stride,lo,hi,u,prev):
        i = self.t
        self.t += 1
        if i>=20 or x is None or x[4]>=-.85:
            self.window.clear()
            return u
        key = segments.feature(x,q,ref,prev)
        prediction = q[:5]+stride[:5]*self.model.query(key)
        self.window.append(prediction)
        if self.overlap:
            target = np.mean([v[j] for j,v in enumerate(reversed(self.window))],axis=0)
        else:
            target = prediction[0]
        desired = np.clip((np.clip(target,lo[:5],hi[:5])-ref[:5])/stride[:5],-.8,.8)
        out = u.copy()
        out[:5] = .5*(u[:5]+desired)
        self.forecasts.append(dict(i=i,n=len(self.window),target=target.tolist(),base=u.tolist()))
        return out


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p["pins"].items())
    return p


def run(part):
    p = check()
    with np.load(MODEL) as data:
        model = Forecast(data)
    A.S.C.worker([part])
    assert np.array_equal(model.stride,A.S.M.WORLD[0][1][2])
    for c in p["cases"][part::3]:
        dest = ROOT/f'{c["id"]}.json'
        if dest.exists():
            assert _read(dest)["protocol"]==_hash(PLAN)
            continue
        original = A.grade_record(c["origin"],0)
        start = process_time()
        with patch.object(A.S.M.C.core,"draw",A.DRAW), A.S.C.NEAR.local.partner.enabled([]):
            s = A.snapshot(c)
            result = dict(protocol=_hash(PLAN),id=c["id"],roles={})
            for role in ROLES:
                actor = Control(model,role=="overlap")
                with patch.object(A.skill,"direct",actor):
                    r = A.branch(c,"zero" if role=="stock" else "student",None,{"student":None},s)
                if not r["scorable"] or r["target"]["incoming"]!=c["arrival"]:
                    raise ValueError(f"Unmatched case {c['id']} {role}")
                if role=="stock":
                    t = r["cut"]["t"]
                    assert original["actions"][t:t+len(r["actual_suffix"])]==r["actual_suffix"]
                    assert r["target"]==A.receipts.pair_result(original,0)
                f = ROOT/f'{c["id"]}-{role}.json.gz'
                _write(f,dict(r,role=role,forecasts=actor.forecasts,protocol=_hash(PLAN)))
                result["roles"][role]=dict(r["target"],sha256=_hash(f))
        result["cpu"] = process_time()-start
        _write(dest,result)
        print(c["id"],[int(r["legal"]) for r in result["roles"].values()],round(result["cpu"],2),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("stage",choices=("design","run"))
    ap.add_argument("--part",type=int,choices=range(3),default=0)
    args = ap.parse_args()
    design() if args.stage=="design" else run(args.part)
