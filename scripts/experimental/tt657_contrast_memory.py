"""Learn an optical correction from contrasting outcomes of opposite coordinated drives."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import os
import numpy as np
from scipy.spatial.distance import cdist

from . import tt656_feedback_rollout as F
from .tt4_transfer_trial import _read, _write, _hash

T,D = F.T,F.T.D
ROOT = Path("artifacts/tt657_contrast_memory")
PLAN = ROOT/"protocol.json"
RADIUS = .48
SEED = 65703
ROLES = ("base","constant","shuffle","faults","all")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    F.check()
    s = F.ROOT/"summary.json"
    assert _read(s)["passed"]
    files = [Path(__file__),Path(F.__file__),F.PLAN,s,T.MODEL,T.ROOT/"practice.json",
             *sorted(T.ROOT.glob("practice-*.json.gz"))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="TT655 optical drive with fixed TT653 refitted feedback. Use previous TT568 practice only. "
               "Try ten orthogonal drive changes and their opposites over two three-tick phases. An opposite "
               "pair with one legal return provides evidence in favor of the successful direction. Infer a "
               "local correction by recursive least squares on the six optical inputs with Gaussian kernel. "
               "Keep evidence from initial successes as well as mistakes. Test on all omitted parent games. "
               "Compare unchanged optical drive, pooled correction, shuffled labels, and learning only from "
               "initial faults. Same actions and body feedback for every fitted variant. No planner in readout.",
        gate="Need at least eight of 15 original faults to have a legal probe and ten original paid "
             "approaches with opposite outcomes. Cross-fit with each parent omitted. Require at least 4 net "
             "new modeled returns over 133, <=3 lost, and beat constant, shuffled, faults-only. Only if passed "
             "test TT571. This is a mechanism pilot on historical training inputs, not qualification."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def basis(i):
    # QR fixes a full set of independent directions per sight.
    return np.linalg.qr(np.random.default_rng(SEED+i).normal(size=(10,10)))[0]


def modify(drive,changes):
    out = np.tile(drive,(len(changes),1,1))
    out[:,:6] += np.repeat(changes.reshape(-1,2,5),3,axis=1)
    return out


def effect(i,ok):
    # The midpoint between a winner and the origin gets half one probe's projection.
    ok = np.asarray(ok,dtype=float)
    signs = ok[1:11]-ok[11:]
    return .5*RADIUS*(signs@basis(i))


def score(row,actor,grader,limits,changes):
    k,q,ref = D.packet(row)
    prev = np.array(row["history"][D.T.WINDOW-1]["q"])
    drive = actor.read(k,q)["optical"]
    drives = modify(drive,changes)
    D.T.fast.load_state(grader,row["history"],D.T.WINDOW)
    loss,ok,_,_ = F.score(grader,drives,actor.gain,q,prev,ref,limits[0])
    return dict(k=k[:6].tolist(),ok=ok.tolist(),loss=loss.tolist())


def practice(part):
    os.sched_setaffinity(0,{part})
    check()
    f = ROOT/f"practice-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    actor = T.Policy()
    F.compiled()
    limits = D.prior.limits()
    prior = {v["i"]:v for v in _read(T.ROOT/f"practice-{part}.json.gz")["rows"]}
    out = []
    with D.E.grade_environment() as grader:
        for i,r in enumerate(D.prior.records("practice")):
            if i%4!=part:
                continue
            start = process_time()
            b = basis(i)
            v = score(r,actor,grader,limits,RADIUS*np.vstack([np.zeros(10),b,-b]))
            assert v["ok"][0]==prior[i]["legal"][3]
            out.append(dict(v,i=i,parent=r["case"]["parent"],cpu=process_time()-start))
    _write(f,dict(protocol=_hash(PLAN),rows=out))
    print(part,len(out),flush=True)


class Memory:
    """Online Gaussian kernel ridge with block inverse updates."""
    def __init__(self):
        self.x = np.empty((0,6))
        self.inv = np.empty((0,0))
        self.y = np.empty((0,10))

    def features(self,k):
        return np.exp(-.5*cdist(self.x,k[None,:],metric="sqeuclidean")[:,0])

    def add(self,k,y):
        v = self.features(k)
        a = self.inv@v
        w = np.r_[a,-1.]
        self.inv = np.pad(self.inv,((0,1),(0,1)))+np.outer(w,w)/(1.25-v@a)
        self.x = np.vstack([self.x,k])
        self.y = np.vstack([self.y,y])

    def read(self,k):
        change = (self.features(k)@self.inv)@self.y
        return change*min(1.,RADIUS/max(1.e-10,np.linalg.norm(change)))


def fit(rows,omit):
    keep = [r for r in rows if r["parent"]!=omit]
    y = np.array([effect(r["i"],r["ok"]) for r in keep])
    order = np.random.default_rng(SEED).permutation(len(y))
    memory = {role:Memory() for role in ROLES[2:]}
    for i,r in enumerate(keep):
        k = np.array(r["k"])
        memory["all"].add(k,y[i])
        memory["shuffle"].add(k,y[order[i]])
        if not r["ok"][0]:
            memory["faults"].add(k,y[i])
    return memory,y.mean(0)


def report():
    check()
    files = [ROOT/f"practice-{i}.json.gz" for i in range(4)]
    rows = []
    for f in files:
        z = _read(f)
        assert z["protocol"]==_hash(PLAN)
        rows.extend(z["rows"])
    rows.sort(key=lambda r:r["i"])
    assert [r["i"] for r in rows]==list(range(148))
    legal = np.array([r["ok"] for r in rows])
    assert legal[:,0].sum()==133
    active = (legal[:,1:11]!=legal[:,11:]).any(1)
    paid = int((legal[:,0]&active).sum())
    faults = int((~legal[:,0]&legal.any(1)).sum())
    out = dict(protocol=_hash(PLAN),paid=paid,faults=faults,fail_contrast=int((~legal[:,0]&active).sum()),
               files={f.name:_hash(f) for f in files},cpu=sum(v["cpu"] for v in rows),advance=False)
    if paid>=10 and faults>=8:
        actor = T.Policy()
        limits = D.prior.limits()
        F.compiled()
        held = []
        with D.E.grade_environment() as grader:
            start = process_time()
            fits = {p:fit(rows,p) for p in {v["parent"] for v in rows}}
            for r,s in zip(rows,D.prior.records("practice"),strict=True):
                assert r["parent"]==s["case"]["parent"]
                memories,avg = fits[r["parent"]]
                changes = np.array([np.zeros(10),avg]+[m.read(np.array(r["k"])) for m in memories.values()])
                v = score(s,actor,grader,limits,changes)
                assert v["ok"][0]==r["ok"][0] and v["k"]==r["k"]
                held.append(dict(v,i=r["i"],changes=changes.tolist()))
        ok = np.array([r["ok"] for r in held])
        stats = {k:dict(legal=int(a.sum()),saved=int((a&~ok[:,0]).sum()),lost=int((~a&ok[:,0]).sum()))
                 for k,a in zip(ROLES,ok.T,strict=True)}
        f = ROOT/"omitted.json.gz"
        _write(f,dict(rows=held,protocol=_hash(PLAN)))
        a = stats["all"]
        advance = a["legal"]>=137 and a["lost"]<=3 and all(a["legal"]>stats[k]["legal"] for k in ROLES[:-1])
        out.update(held=_hash(f),stats=stats,held_cpu=process_time()-start,advance=advance)
    print(out)
    _write(ROOT/"summary.json",out)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","report","0","1","2","3"])
    v = ap.parse_args().mode
    if v=="design":
        design()
    elif v=="report":
        report()
    else:
        practice(int(v))
