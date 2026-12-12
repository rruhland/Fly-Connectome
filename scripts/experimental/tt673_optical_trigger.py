"""Trigger a direct feedback stroke by optical time to the striking region."""
import sys
from pathlib import Path
from time import process_time
import numpy as np

from . import tt672_whole_policy as P
from .tt4_transfer_trial import _read,_write,_hash

D,L,T,F = P.D,P.L,P.T,P.F
ROOT = Path("artifacts/tt673_optical_trigger")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"bank.npz"
ROLES = ("fixed10","fixed15","optical")
START = P.R.ONSET


def remaining(x):
    return 60.*(-1.53-x[1])/x[4] if x is not None and x[4]<-.85 else np.inf


def trigger(h,t):
    return next((i for i in range(4, min(26,len(h)-t)) if remaining(h[t+i]["x"])<=6.5),None)


def delay(h,t,role):
    if role=="optical":
        return trigger(h,t)
    return dict(fixed10=10,fixed15=15)[role]


def slow(h):
    eta = remaining(h[START+10]["x"])
    return np.isfinite(eta) and eta>8.


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    P.check()
    L.T.check()
    assert not _read(P.ROOT/"summary.json")["advance"]
    files = [Path(__file__),Path(T.__file__),Path(L.__file__),Path(F.__file__),P.PLAN,P.ROOT/"summary.json",
             P.M.PLAN,P.M.ROOT/"summary.json",L.T.MODEL,L.T.PLAN,D.T.PLAN,D.T.ROOT/"summary.json",
             *[D.T.path(g) for g in _read(D.T.PLAN)["games"]]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Astra suggested triggering the receiving arm by time remaining. Inspecting historical "
               "TT643 contact timing on both panels suggested the threshold. All four TT671 unresolved "
               "receives belong to the 11 TT568 slow cases, with more than eight projected controls "
               "to y=-1.53 at cue+10. On this subgroup compare fixed +10, +15 and the first inward "
               "public packet since +4 with time remaining <=6.5 controls. Train TT655 feedback "
               "drives from the same 960 earlier demonstrations at each corresponding trigger, "
               "excluding unavailable donor packets. Use actual public TT553 history up to each "
               "decision, then ten controls and hold. Fixed +10 as reference. No future packets "
               "in features. This is a development diagnostic only.",
        gate="Require >=2 net gains over fixed10 with zero losses and strictly more legal than fixed15 "
             "on 11 slow TT568 cases. Then freeze and check on nine slow TT571 requiring no losses "
             "vs fixed10 and >=1 gain, matching or beating fixed15. Only then test delayed trigger "
             "on native slow cases. No qualification or independent status for these inspected games."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def fit():
    check()
    start = process_time()
    stride = D.prior.limits()[0][:5]
    with np.load(L.T.MODEL) as z:
        gain = z["gain"]
        keys,base = z["x"][:,:6],z["values"][:,2]
    demos = {r:[] for r in ROLES}
    for g in _read(L.T.PLAN)["games"]:
        for obs,t,*_ in D.E.T.examples(g):
            for r in ROLES:
                dt = delay(obs,t-10,r)
                if dt is None:
                    continue
                cut = t-10+dt
                if cut+10>=len(obs) or not np.isfinite(remaining(obs[cut]["x"])):
                    continue
                states = np.stack([L.B.body(obs[j]["q"],obs[j-1]["q"],obs[j]["ref"]) for j in range(cut,cut+10)])
                ref = np.array([v["ref"][:5] for v in obs[cut:cut+11]])
                drive = np.diff(ref,axis=0)/stride+states@gain.T
                demos[r].append((L.key(obs[cut]["x"]),drive,dt))
    data = {}
    for r,examples in demos.items():
        data[r+"_x"],data[r+"_y"],data[r+"_t"] = map(np.stack,zip(*examples))
    np.testing.assert_array_equal(data["fixed10_x"],keys)
    np.testing.assert_allclose(data["fixed10_y"],base,rtol=0,atol=1.e-10)
    np.savez_compressed(MODEL,**data,gain=gain)
    counts = {r:len(z) for r,z in demos.items()}
    print(counts,flush=True)
    _write(ROOT/"fit.json",dict(protocol=_hash(PLAN),model=_hash(MODEL),counts=counts,cpu=process_time()-start))


class Player:
    def __init__(self):
        meta = _read(ROOT/"fit.json")
        assert meta["protocol"]==_hash(PLAN) and meta["model"]==_hash(MODEL)
        with np.load(MODEL) as z:
            self.heads = {r:D.E.T.J.Prior(z[r+"_x"],z[r+"_y"]) for r in ROLES}
            self.gain = z["gain"]

    def predict(self,role,x):
        return self.heads[role].predict(L.key(x)).reshape(10,5)


def trial(grader,h,role,actor,stride):
    dt = delay(h,START,role)
    assert dt is not None
    t = START+dt
    assert t>=D.T.WINDOW and np.isfinite(remaining(h[t]["x"]))
    D.T.fast.load_state(grader,h,t)
    drive = actor.predict(role,h[t]["x"])
    q,prev,ref = np.array(h[t]["q"]),np.array(h[t-1]["q"]),np.array(h[t]["ref"])
    grade = T.grade(grader,drive[None],actor.gain,q,prev,ref,stride)[0]
    return dict(dt=dt,grade=grade.tolist())


def summarize(rows,mode):
    legal = {k:{r["i"] for r in rows if r["out"][k]["grade"][1]} for k in ROLES}
    a,b,c = [legal[k] for k in ROLES]
    ok = not a-c and (len(c)>=len(a)+2 and len(c)>len(b) if mode=="practice"
                      else len(c)>len(a) and len(c)>=len(b))
    return dict(legal={k:len(v) for k,v in legal.items()},advance=ok,saved=sorted(c-a),lost=sorted(a-c))


def run(mode):
    check()
    if mode=="transfer":
        assert _read(ROOT/"practice.json")["advance"]
    actor = Player()
    stride = D.prior.limits()[0]
    F.compiled()
    rows = []
    with D.E.grade_environment() as grader:
        for i,r in enumerate(D.prior.records(mode)):
            h = r["history"]
            if not slow(h):
                continue
            start = process_time()
            out = {k:trial(grader,h,k,actor,stride) for k in ROLES}
            rows.append(dict(i=i,parent=r["case"]["parent"],paid=r["case"]["paid"],
                             arrival=r["case"]["arrival"],out=out,cpu=process_time()-start))
    assert len(rows)==(11 if mode=="practice" else 9)
    if mode=="practice":
        old,_ = P.old.collect()
        for r in rows:
            np.testing.assert_allclose(r["out"]["fixed10"]["grade"],old[r["i"]]["grades"][0][0],atol=1.e-8,rtol=0)
    result = summarize(rows,mode)
    print(mode,result,flush=True)
    _write(ROOT/f"{mode}.json",dict(result,protocol=_hash(PLAN),rows=rows,cpu=sum(r["cpu"] for r in rows)))


if __name__=="__main__":
    if sys.argv[1]=="design":
        design()
        fit()
    else:
        run(sys.argv[1])
