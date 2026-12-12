"""Learn to preserve a departure across changes of preparation by paired practice."""
from pathlib import Path
import os,sys
from time import process_time
import numpy as np

from . import tt680_oblique_lessons as A, tt671_movement_pairs as M
from .tt4_transfer_trial import _hash,_read,_write

T,D,F,R = A.T,A.D,A.F,M.R
ROOT = Path("artifacts/tt685_effect_reflex")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"reflex.npz"
ROLES = ("donor","unchanged","body","flight","reversed")
SCALE = T.B.SCALE
PULSE = .09


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    A.check()
    M.check()
    files = [Path(__file__),Path(M.__file__),Path(R.__file__),Path(F.F.__file__),F.F.CPP,
             M.PLAN,M.BANK,M.L.BANK,A.PLAN,A.C.B.BANK,T.MODEL,T.PLAN,D.PLAN,
             *sorted(T.ROOT.glob("practice-*.json.gz")),*sorted(T.ROOT.glob("transfer-*.json.gz"))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="At +10 take the TT655 drive from the original preparation. Hold optical sight fixed "
               "and change preparation to TT669. On 620 TT678 practice examples add one paired random "
               "signed intervention on the first six commands in two blocks of three. Fit the change "
               "in outgoing velocity from starting body change and intervention by ridge regression "
               "on contacts, including faults. Compare to fitting the same change in six-tick joint "
               "pose and last increment. Compile each fit into a single damped inverse for a drive "
               "correction at +10. No search. Only the training grade uses modeled ball departures. "
               "On the two separate TT643 historical panels provide the exact original body packet "
               "as a diagnostic target, with no actions or outcomes from the future. Evaluate among "
               "nominally successful donor strokes. Count every lost departure as a 3 m/s error, "
               "clip other errors to 3 m/s. Compare with zero correction and reversed flight reflex.",
        gate="First require >=15% lower mean capped departure error than unchanged, >=4 net legal "
             "recoveries and better legal count than reversed on TT568. Then repeat the same on "
             "TT571 for the passing role only. Stop if neither qualifies. Exact target bodies are "
             "not available in live play. A learned body target is required before deployment."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())


def perturb(delta):
    return np.pad(np.repeat(np.asarray(delta).reshape(-1,2,5),3,axis=1),((0,0),(0,4),(0,0)))


def probe(i):
    p = np.random.default_rng([685,i]).choice([-1.,1.],10)
    return np.stack([np.zeros(10),p,-p])


def readout(grader,drives,actor,body,stride):
    loss,ok,trace,feedback = F.F.score(grader,drives,actor.gain,*body,stride,traces=True)
    q = trace[:,6,6:11]
    pose = np.column_stack([q,q-trace[:,5,6:11]])
    return [dict(legal=bool(a),v=b[2:5].tolist() if b[1] else None,
                 arm=c.tolist() if np.isfinite(c).all() else None)
            for a,b,c in zip(ok,feedback,pose,strict=True)]


def matrices(rows,key):
    x,y = [],[]
    for v in rows:
        original = v["results"][0][key]
        if original is None:
            continue
        for p,r in zip(probe(v["i"]),v["results"][1:],strict=True):
            if r[key] is None:
                continue
            x.append(np.r_[v["state"],p])
            y.append(np.subtract(r[key],original))
    x,y = np.stack(x),np.stack(y)
    # One unit is approximately the change that matters at contact.
    scale = np.full(3,.5) if key=="v" else np.repeat([.03,.012],5)
    y = y/scale
    w = np.ones(len(y))
    for _ in range(3):
        gram = x.T*w
        coef = np.linalg.solve(gram@x+10*np.eye(x.shape[1]),gram@y)
        w = 1./np.maximum(1.,np.linalg.norm(y-x@coef,axis=1)/np.sqrt(len(scale)))
    a,b = coef[:15].T,coef[15:].T
    return -np.linalg.solve(b.T@b+.12*np.eye(10),b.T@a),len(y)


def predict(m,state):
    flight = np.clip(m["flight"]@state,-2.,2.)
    body = np.clip(m["body"]@state,-2.,2.)
    return np.stack([np.zeros(10),body,flight,-flight])


def trial(grader,row,i,actor,early,limits,m):
    h = row["history"][:25]
    k,q,ref = D.packet(row)
    orig = q,np.array(h[-2]["q"]),ref
    d = actor.opt.predict(k[:6])[-50:].reshape(1,10,5)
    D.T.fast.load_state(grader,h,24)
    donor = readout(grader,d,actor,orig,limits[0])
    now = R.prepare(grader,h,limits,early.start(1))
    state = (T.B.body(*now)-T.B.body(*orig))/SCALE
    u = probe(i) if m is None else predict(m,state)
    results = readout(grader,d+PULSE*perturb(u),actor,now,limits[0])
    return dict(i=i,parent=row["case"]["parent"],arrival=row["case"]["arrival"],state=state.tolist(),
                results=donor+results)


def run(mode,part):
    os.sched_setaffinity(0,{part})
    check()
    f = ROOT/f"{mode}-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    if mode=="train":
        rows,m,fit = _read(A.C.B.BANK)["rows"],None,None
    else:
        if mode=="transfer":
            assert _read(ROOT/"practice.json")["selected"]
        rows = list(D.prior.records(mode))
        fit = _hash(MODEL)
        assert _read(ROOT/"fit.json")["model"]==fit
        with np.load(MODEL) as z:
            m = dict(z)
        assert not set(v["case"]["parent"] for v in rows).intersection(_read(ROOT/"fit.json")["parents"])
    F.F.compiled()
    actor,early,limits = T.Policy(),M.Actions(),D.prior.limits()
    out = []
    with D.E.grade_environment() as g:
        for i in range(part,len(rows),4):
            start = process_time()
            v = trial(g,rows[i],i,actor,early,limits,m)
            out.append(dict(v,cpu=process_time()-start))
    _write(f,dict(protocol=_hash(PLAN),model=fit,rows=out))
    print(mode,part,len(out),flush=True)


def collect(mode):
    check()
    files = sorted(ROOT.glob(f"{mode}-*.json.gz"))
    rows = []
    for f in files:
        r = _read(f)
        assert r["protocol"]==_hash(PLAN) and (mode=="train" or r["model"]==_hash(MODEL))
        rows.extend(r["rows"])
    rows.sort(key=lambda v:v["i"])
    assert [r["i"] for r in rows]==list(range(dict(train=620,practice=148,transfer=178)[mode]))
    return rows,dict(protocol=_hash(PLAN),cpu=sum(r["cpu"] for r in rows),
                     files={f.name:_hash(f) for f in files})


def err(a,b):
    if b is None:
        return 3.
    return min(3.,float(np.linalg.norm(np.subtract(a,b))))


def report(mode):
    rows,out = collect(mode)
    if mode=="train":
        a,n = matrices(rows,"v")
        b,k = matrices(rows,"arm")
        np.savez_compressed(MODEL,flight=a,body=b)
        _write(ROOT/"fit.json",dict(out,model=_hash(MODEL),parents=sorted({r["parent"] for r in rows}),
                                    velocity_pairs=n,arm_pairs=k))
        print(n,k,out["cpu"])
        return
    base = {v["i"]:v["legal"][3] for j in range(4) for v in _read(T.ROOT/f"{mode}-{j}.json.gz")["rows"]}
    assert [v["results"][0]["legal"] for v in rows]==[base[i] for i in range(len(rows))]
    use = [v["results"] for v in rows if v["results"][0]["legal"]]
    assert all(v[0]["v"] is not None for v in use)
    scores = {}
    for j,role in enumerate(ROLES):
        scores[role] = dict(legal=sum(r[j]["legal"] for r in use),
            all_legal=sum(v["results"][j]["legal"] for v in rows),
            error=float(np.mean([err(r[0]["v"],r[j]["v"]) for r in use])),
            gains=sum(r[j]["legal"] and not r[1]["legal"] for r in use),
            losses=sum(not r[j]["legal"] and r[1]["legal"] for r in use))
    eligible = ["flight","body"] if mode=="practice" else _read(ROOT/"practice.json")["selected"]
    selected = [role for role in eligible if scores[role]["error"]<=.85*scores["unchanged"]["error"]
                and scores[role]["legal"]>=scores["unchanged"]["legal"]+4
                and scores[role]["legal"]>scores["reversed"]["legal"]]
    print(mode,out["cpu"],scores,selected)
    _write(ROOT/f"{mode}.json",dict(out,model=_hash(MODEL),scores=scores,selected=selected))


if __name__=="__main__":
    what = sys.argv[1]
    if what=="design":
        design()
    elif len(sys.argv)>2:
        run(what,int(sys.argv[2]))
    else:
        report(what)
