"""Project sets of coordinated teacher movements onto a shared direct controller."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from . import tt628_report as collect, tt625_body_embedding as representation
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

T = collect.T
A,S = T.A,T.S
ROOT = Path("artifacts/tt629_joint_projection")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"weights.npz"
N = T.N
ROLES = ("single","joint")
RIDGE = .18
WIDTH = 2.


def key(x,q,ref,prev):
    return T.D.nominal.L.T.forecast.segments.feature(x,q,ref,prev)


def demonstrations(files):
    for f in files:
        r = _read(f)["record"]
        obs = r["public_demonstration"]
        for d in r["placements"]["delivered"]:
            if not d["near_contact"] or not d["far_contact"] or not d["near_landed"]:
                continue
            ticks = [s["tick"] for s in r["searches"] if d["far_contact"]["step"]<=s["tick"]<d["near_contact"]["step"]]
            if not ticks:
                continue
            t = ticks[0]+T.OFFSET
            row = obs[t]
            if row["x"] is None or row["x"][4]>=-.85 or t+N>=len(obs):
                continue
            yield (key(row["x"],row["q"],row["ref"],obs[t-1]["q"]),
                   np.array([v["ref"][:5] for v in obs[t+1:t+1+N]])-row["q"][:5])


class Prior:
    def __init__(self,x,y):
        self.x = x
        self.y = y.reshape(len(x),-1)
        self.tree = cKDTree(x)

    def predict(self,k):
        d,ids = self.tree.query(k,k=80)
        z = np.column_stack([np.ones(len(ids)),self.x[ids]-k])
        w = 1./np.maximum(d,.12)**2
        weighted = z.T*(w/w.sum())
        reg = np.diag(np.r_[0.,np.full(len(k),.025)])
        return np.linalg.solve(weighted@z+reg,weighted@self.y[ids])[0]


def kernel(x,y):
    return np.exp(-.5*cdist(x,y,metric="sqeuclidean")/WIDTH**2)


def project(options,base,initial,gram):
    # Minimize squared distance to one accepted trajectory per example plus
    # the squared RKHS norm of the residual. Each step solves one block exactly.
    op = np.linalg.inv(gram+RIDGE*np.eye(len(gram)))
    assignment = list(initial)
    trace = []
    for _ in range(100):
        targets = np.stack([v[i] for v,i in zip(options,assignment,strict=True)])
        beta = op@(targets-base)
        pred = base+gram@beta
        loss = float(np.sum((targets-pred)**2)+RIDGE*np.sum(beta*(gram@beta)))
        assert not trace or loss<=trace[-1]["loss"]+1e-9
        trace.append(dict(loss=loss,indices=assignment))
        if len(trace)==1:
            single = beta.copy()
        update = [int(np.argmin(np.sum((v-y)**2,axis=1))) for v,y in zip(options,pred,strict=True)]
        if update==assignment:
            return single,beta,trace
        assignment = update
    raise ValueError("Projection failed to converge")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    start = process_time()
    p = T.check()
    summary = T.ROOT/"summary.json"
    assert _read(summary)["advance"]
    files = list(map(Path,_read(representation.SOURCES)["demos"]))
    assert not set(_read(f)["id"] for f in files).intersection(c["id"] for c in p["held"])
    px,py = [np.stack(v) for v in zip(*demonstrations(files))]
    prior = Prior(px,py)
    options,initial,keys,base,examples = [],[],[],[],[]
    for f,z in collect.entries(p):
        for r in z["rows"]:
            movements = [v["path"] for v in r["choices"]]
            if r["case"]["paid"]:
                movements.append(r["real"])
            if not movements:
                continue
            ref = np.asarray(r["q"][:5])
            k = key(r["x"],r["q"],r["ref"],r["prev"])
            v = (np.asarray(movements)-ref).reshape(len(movements),-1)
            raw = (np.array(r["real"])-ref).ravel()
            options.append(v)
            initial.append(int(np.argmin(np.sum((v-raw)**2,axis=1))))
            base.append(prior.predict(k))
            keys.append(k)
            examples.append(dict(file=str(f),arrival=r["case"]["arrival"],n=len(v),prior_paid=r["case"]["paid"]))
    keys = np.stack(keys)
    single,joint,trace = project(options,np.stack(base),initial,kernel(keys,keys))
    np.savez_compressed(MODEL,x=px,y=py,keys=keys,single=single,joint=joint)
    changed = sum(i!=j for i,j in zip(initial,trace[-1]["indices"],strict=True))
    assert changed>0
    pins = [Path(__file__),Path(T.__file__),Path(collect.__file__),Path(A.__file__),T.PLAN,summary,
            *files,MODEL,*sorted(T.ROOT.glob("set-*.json.gz"))]
    out = dict(cases=p["held"],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in pins},
               roles=ROLES,training=examples,projection=trace,changed=changed,demonstrations=len(px),
               cpu=process_time()-start,method="Both learn a prior from actual TT476 public strokes. Fit a "
               "kernel ridge residual on TT628 acceptable movements. Single uses targets closest to original "
               "TT553. Joint alternates whole-movement assignment and least squares to convergence. Predict "
               "the next fifteen joint reference positions relative to the current encoders at onset+5. "
               "Each control blends attainable tracking with equal live TT553. Stop on outward motion. "
               "Evaluate every held approach on target and subsequent actual offer. No deployed teacher.",
               gate="Joint must save >=4/8, lose <=1/8, improve by two legal over single, and keep at least "
                    "as many subsequent legal returns as stock. Report both and every disagreement.")
    _write(PLAN,out)
    print(len(px),len(keys),changed,[r["loss"] for r in trace],flush=True)


class Direct:
    def __init__(self,data,role):
        self.prior = Prior(data["x"],data["y"])
        self.keys = data["keys"]
        self.beta = data[role]
        self.i = 0
        self.y = None

    def __call__(self,unused,x,q,ref,stride,lo,hi,u,prev):
        j = self.i-T.OFFSET
        self.i += 1
        if j==0 and x is not None and x[4]<-.85:
            k = key(x,q,ref,prev)
            estimate = self.prior.predict(k)+kernel(k[None],self.keys)[0]@self.beta
            self.y = q[:5]+estimate.reshape(N,5)
        if self.y is None or j<0 or j>=N or x is None or x[4]>=-.85:
            return u
        v = u.copy()
        target = np.clip(self.y[j],lo[:5],hi[:5])
        v[:5] = .5*(u[:5]+np.clip((target-ref[:5])/stride[:5],-.8,.8))
        return v


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    T.check()
    return p


def run(part):
    p = check()
    S.C.worker([part])
    with np.load(MODEL) as model:
        data = dict(model)
    for i in range(part,len(p["cases"]),4):
        f = ROOT/f"trial-{i:02}.json.gz"
        if f.exists():
            assert _read(f)["protocol"]==_hash(PLAN)
            continue
        c = p["cases"][i]
        before = A.grade_record(c["origin"],c["point"])
        original = A.receipts.pair_result(before,c["leg"])
        assert original["legal"]==c["paid"] and original["incoming"]==c["arrival"]
        results = {}
        start = process_time()
        with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
            s = A.snapshot(c)
            t = s["cut"]["t"]
            for role in ROLES:
                actor = Direct(data,role)
                with patch.object(A.skill,"direct",actor):
                    r = A.branch(c,"student",None,{"student":None},s)
                assert r["scorable"] and r["target"]["incoming"]==c["arrival"],(i,role)
                assert r["actual_suffix"][:T.OFFSET]==before["actions"][t:t+T.OFFSET]
                results[role] = dict(r,forecast=None if actor.y is None else actor.y.tolist())
            _write(f,dict(i=i,protocol=_hash(PLAN),source=original,roles=results,cpu=process_time()-start))
            print(i,c["id"],c["paid"],[v["target"]["legal"] for v in results.values()],flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    arg = ap.parse_args().mode
    design() if arg=="design" else run(int(arg))
