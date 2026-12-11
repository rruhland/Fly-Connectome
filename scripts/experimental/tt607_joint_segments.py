"""Learn short signed joint movements from public histories and actual returned balls."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt503_factored_servo as stock, tt606_compression as trial
from .tt4_transfer_trial import _read, _write, _hash

A = trial.A
ROOT = Path("artifacts/tt607_joint_segments")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"movements.npz"
ROLES = ("two","blend")


def feature(x,q,ref,prev):
    # Scale on typical motion increments rather than the absolute joint range.
    return np.r_[(np.asarray(x)-[0.,-1.,.95,0.,-3.7,0.])/[.16,.31,.12,.88,.7,1.35],
                 np.asarray(q)[:5]/.28, np.subtract(ref,q)[:5]/.12, np.subtract(q,prev)[:5]/.046]


def label(tape):
    a = np.asarray(tape)[:,:5]
    if len(a)!=5 or np.max(abs(a))>.800001:
        raise ValueError("Expected a feasible five-command movement")
    return np.stack([a[:2].mean(0),a[2:].mean(0)])


def lessons(record):
    # Each paid receive supplies up to four blocks. No hit timing or other native
    # measurement is used as a predictor. The past demonstration defines targets.
    obs = record["public_demonstration"]
    commands = record["actions"]
    ticks = set(s["tick"] for s in record["searches"])
    for d in record["placements"]["delivered"]:
        if not d["near_landed"] or not d["near_contact"]:
            continue
        first = d["far_contact"]["step"]-1
        last = d["near_contact"]["step"]-1
        for t in range(first,last+1):
            if t not in ticks or t+5>len(obs):
                continue
            a = obs[t]
            assert t==a["t"] and t>0 and a["x"] is not None
            yield feature(a["x"],a["q"],a["ref"],obs[t-1]["q"]),label(commands[t:t+5])


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    if _read(trial.ROOT/"summary.json")["advance"]!="two":
        raise ValueError("Physical compression gate closed")
    cases = trial.check()["cases"]
    held = {c["id"] for c in cases}
    files = list(map(Path,_read(stock.PLAN)["demos"]))
    paths = [*files,Path(__file__),stock.PLAN,trial.PLAN,trial.ROOT/"summary.json"]
    x,y,groups = [],[],[]
    start = process_time()
    for f in files:
        z = _read(f)
        assert z["id"] not in held
        for key,control in lessons(z["record"]):
            x.append(key)
            y.append(control)
            groups.append(z["id"])
    np.savez_compressed(MODEL,x=x,y=y,groups=groups)
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in [*paths,MODEL]}
    _write(PLAN,dict(cases=cases,roles=ROLES,pins=pins,n=len(x),sources=sorted(set(groups)),fit_cpu=process_time()-start,
                     design="TT476 paid 2+3 signed joint segments, predicted every five ticks from current public inputs. "
                            "Issue the fitted movement or an equal mix with TT503. No assist at any point in the receive. "
                            "Start on the original matched TT503 public cue, then return to TT503 after 20 clocks or exit.",
                     gate="Only advance to an independent panel if at least three of eight faults recovered and "
                          "at least seven of eight originally paid kept. Paired training diagnostic only."))
    print("Lessons",len(x),"releases",len(set(groups)),flush=True)


class Memory:
    def __init__(self,x,y):
        self.x = x
        self.y = y.reshape(len(y),10)
        self.tree = cKDTree(x)

    def query(self,key):
        d,idx = self.tree.query(key,k=min(80,len(self.x)))
        offsets = self.x[idx]-key
        weights = 1/np.maximum(.12,d)**2
        weights /= weights.sum()
        z = np.column_stack([np.ones(len(idx)),offsets])
        regularizer = np.diag(np.r_[0.,np.full(len(key),.025)])
        gram = z.T*weights
        pred = np.linalg.solve(gram@z+regularizer,gram@self.y[idx])[0]
        return np.clip(pred.reshape(2,5),-.8,.8)


class Stroke:
    def __init__(self,memory,blend):
        self.memory = memory
        self.blend = blend
        self.clock = 0
        self.predictions = []
        self.current = None

    def __call__(self,unused,x,q,ref,stride,lo,hi,u,prev):
        i = self.clock
        self.clock += 1
        if i>=20:
            return u
        if i%5==0:
            self.current = None
            if x is not None and x[4]<-.85:
                key = feature(x,q,ref,prev)
                self.current = self.memory.query(key)
                self.predictions.append(dict(i=i,key=key.tolist(),movement=self.current.tolist()))
        if self.current is None:
            return u
        v = u.copy()
        request = self.current[int(i%5>=2)]
        limited = A.receipts.rails.limit_signed(request,ref[:5],stride[:5],lo[:5],hi[:5])
        v[:5] = .5*(limited+u[:5]) if self.blend else limited
        return v


def check():
    p = _read(PLAN)
    if any(_hash(Path(f))!=v for f,v in p["pins"].items()):
        raise ValueError("Model or protocol input changed")
    trial.check()
    return p


def run(part):
    p = check()
    with np.load(MODEL) as data:
        model = Memory(data["x"],data["y"])
    A.S.C.worker([part])
    for c in p["cases"][part::3]:
        dest = ROOT/f'{c["id"]}.json'
        if dest.exists():
            assert _read(dest)["protocol"]==_hash(PLAN)
            continue
        z = _read(trial.old.archive.output(c,"half"))
        start = process_time()
        with patch.object(A.S.M.C.core,"draw",A.DRAW), A.S.C.NEAR.local.partner.enabled([]):
            k,s = trial.snapshot(c,z)
            out = dict(protocol=_hash(PLAN),id=c["id"],source=z["original"],roles={})
            for role in ROLES:
                actor = Stroke(model,role=="blend")
                with patch.object(A.skill,"direct",actor):
                    r = A.branch(k,"student",None,{"student":None},s)
                assert r["scorable"] and r["target"]["incoming"]==c["arrived"] and actor.predictions
                f = ROOT/f'{c["id"]}-{role}.json.gz'
                _write(f,dict(r,role=role,id=c["id"],protocol=_hash(PLAN),predictions=actor.predictions))
                out["roles"][role]=dict(r["target"],sha256=_hash(f))
        out["cpu"] = process_time()-start
        _write(dest,out)
        print(c["id"],c["paid"],[v["legal"] for v in out["roles"].values()],round(out["cpu"],2),flush=True)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("stage",choices=("design","run"))
    cli.add_argument("--part",type=int,choices=range(3),default=0)
    args = cli.parse_args()
    design() if args.stage=="design" else run(args.part)
