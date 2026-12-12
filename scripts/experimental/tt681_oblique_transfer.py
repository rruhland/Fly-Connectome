"""Can the newly acquired oblique lessons transfer to disjoint physical pupil observations?"""
from pathlib import Path
from time import process_time
import sys,os
import numpy as np

from . import tt680_oblique_lessons as A
from .tt4_transfer_trial import _read,_write,_hash

D,T,F = A.D,A.T,A.F
ROOT = Path("artifacts/tt681_oblique_transfer")
PLAN = ROOT/"protocol.json"
BANK = ROOT/"new_skill.npz"
ROLES = ("prior","append","change","shuffled","own")
CANDIDATES = ("append","change")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    A.check()
    summary = _read(A.ROOT/"rest.json")
    assert summary["advance"] and summary["protocol"]==_hash(A.PLAN)
    files = [Path(__file__),A.PLAN,Path(A.__file__),T.MODEL,T.PLAN,Path(F.__file__),Path(D.E.T.J.__file__),
             A.C.B.BANK,A.ROOT/"rest.json",*(A.ROOT/f for f in summary["files"]),D.T.PLAN,
             *[D.T.path(g) for g in _read(D.T.PLAN)["games"]]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Use only bank TT680 acquired successes for the new teachers. At cue +10 with |vx|>0.5 "
               "compare TT655 with appending successful acquired drives to its prior and with learning the "
               "change as a function of the six optical coordinates. Controls shuffle the acquired changes "
               "or append actual successful TT678 pupil actions. Outside this practiced region all arms "
               "give identical TT655 commands. Evaluate on the 51 TT568 oblique sights, with TT571 "
               "reserved for a passing arm. No TT643 outcome enters training. Native pupil history up to "
               "the decision only. Ten commands closed-loop, then hold in the isolated training evaluator.",
        gate="On TT568 require >=2 additional legal and >=4 more setups, <=1 loss against earlier "
             "experience, and strictly higher sum of legal plus 0.3 times setup count than both "
             "controls. Choose by legal then setup count. On TT571 require >=2 net legal and >=3 extra "
             "setups with <=2 losses and beating both controls again to test in the native court. "
             "No claim of online or autonomous play from cached experiments."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def fit():
    check()
    start = process_time()
    summary = _read(A.ROOT/"rest.json")
    role = summary["selected"]
    rows,files = A.collect("rest")
    assert all(summary["files"][f.name]==_hash(f) for f in files)
    with np.load(T.MODEL) as z:
        gain = z["gain"]
    bank = _read(A.C.B.BANK)["rows"]
    old,learn,own = [],[],[]
    groups = set()
    for v in rows:
        r = bank[v["i"]]
        assert r["case"]["arrival"]==v["arrival"]
        groups.update([r["case"]["parent"],r["case"]["id"]])
        k = D.packet(r)[0][:6]
        if A.grades(v,role)[0,1]:
            learn.append((k,v["targets"][role]))
            old.append(v["original"])
        if r["case"]["paid"]:
            own.append((k,A.replay_drive(r,gain)))
    x,y = map(np.stack,zip(*learn))
    a,b = map(np.stack,zip(*own))
    delta = y-np.array(old)
    shuffled = np.random.default_rng(681).permutation(delta)
    np.savez_compressed(BANK,x=x,y=y,a=a,b=b,delta=delta,shuffled=shuffled)
    fit = dict(groups=sorted(groups),n=len(x),own=len(a),changed=int((abs(delta).max(1)>0).sum()),
               cpu=process_time()-start)
    _write(ROOT/"fit.json",dict(fit,model=_hash(BANK),protocol=_hash(PLAN)))
    print(fit["n"],fit["own"],fit["changed"],flush=True)


class Policy:
    def __init__(self):
        meta = _read(ROOT/"fit.json")
        assert meta["protocol"]==_hash(PLAN) and meta["model"]==_hash(BANK)
        self.groups = set(meta["groups"])
        prior = D.E.T.J.Prior
        with np.load(T.MODEL) as z,np.load(BANK) as b:
            self.gain = z["gain"]
            x,y = z["x"][:,:6],z["values"][:,2].reshape(-1,50)
            self.heads = dict(prior=prior(x,y),append=prior(np.vstack([x,b["x"]]),np.vstack([y,b["y"]])),
                              own=prior(np.vstack([x,b["a"]]),np.vstack([y,b["b"]])),
                              change=prior(b["x"],b["delta"]),shuffled=prior(b["x"],b["shuffled"]))

    def drive(self,k,vx,role):
        if abs(vx)<=.5:
            role = "prior"
        y = self.heads[role].predict(k)
        if role in ("change","shuffled"):
            y += self.heads["prior"].predict(k)
        return y.reshape(10,5)


def evaluate(y,roles,mode):
    m = {}
    for j,role in enumerate(roles):
        base = y[:,0,1].astype(bool)
        good = y[:,j,1].astype(bool)
        m[role] = dict(legal=int(good.sum()),high=int((y[:,j,2]>=1.).sum()),gained=int((good&~base).sum()),
                       lost=int((~good&base).sum()))
    targets = []
    def score(role):
        return m[role]["legal"]+.3*m[role]["high"]
    for role in CANDIDATES:
        if role not in roles:
            continue
        a,b = m[role],m["prior"]
        if (a["legal"]>=b["legal"]+2 and a["high"]>=b["high"]+(4 if mode=="practice" else 3)
                and a["lost"]<=(1 if mode=="practice" else 2) and score(role)>max(score("shuffled"),score("own"))):
            targets.append(role)
    selected = max(targets,key=lambda k:(m[k]["legal"],m[k]["high"])) if targets else None
    return dict(stats=m,selected=selected,advance=bool(selected))


def run(mode):
    os.sched_setaffinity(0,{0})
    check()
    roles = ROLES
    if mode=="transfer":
        selected = _read(ROOT/"practice.json")["selected"]
        assert selected
        roles = ("prior",selected,"shuffled","own")
    actor = Policy()
    F.F.compiled()
    stride = D.prior.limits()[0]
    out = []
    with D.E.grade_environment() as grader:
        for i,r in enumerate(D.prior.records(mode)):
            c,h = r["case"],r["history"]
            assert not actor.groups.intersection([c["parent"],c["id"]])
            vx = h[24]["x"][3]
            if abs(vx)<=.5:
                continue
            start = process_time()
            k,q,ref = D.packet(r)
            prev = np.array(h[23]["q"])
            drives = np.stack([actor.drive(k[:6],vx,role) for role in roles])
            D.T.fast.load_state(grader,h,24)
            y = F.grade(grader,drives,actor.gain,q,prev,ref,stride)
            out.append(dict(i=i,parent=c["parent"],arrival=c["arrival"],grades=y.tolist(),cpu=process_time()-start))
    assert len(out)==(51 if mode=="practice" else 62)
    stats = evaluate(np.array([r["grades"] for r in out]),roles,mode)
    print(stats)
    _write(ROOT/f"{mode}.json",dict(stats,roles=roles,rows=out,protocol=_hash(PLAN),cpu=sum(r["cpu"] for r in out)))


if __name__=="__main__":
    arg = sys.argv[1]
    if arg=="design":
        design()
        fit()
    else:
        run(arg)
