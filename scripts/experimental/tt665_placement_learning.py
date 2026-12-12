"""Learn coordinated drives from legal outcomes and how far back the opponent receives the ball."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import numpy as np

from . import tt657_contrast_memory as M, tt664_setup_credit as delayed
from .tt4_transfer_trial import _read, _write, _hash

F,D,T = M.F,M.D,M.T
ROOT = Path("artifacts/tt665_placement_learning")
PLAN = ROOT/"protocol.json"
ROLES = ("base","constant","shuffle","binary","placement")
TARGET = 1.27


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    M.check()
    delayed.check()
    prior = delayed.ROOT/"summary.json"
    assert _read(prior)["advance"]
    files = [Path(__file__),Path(F.__file__),Path(M.__file__),M.PLAN,M.ROOT/"summary.json",
             prior,delayed.PLAN,T.MODEL,F.PLAN,*sorted(M.ROOT.glob("practice-*.json.gz"))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="TT657 probes, same joint feedback and controls. Score each movement by immediate legal reward "
               "times (1 + 0.3 * clipped normalized setup), where setup is model best postbounce depth minus "
               "absolute lateral offset. A fault earns zero. Update the drive toward the reward-weighted "
               "centroid of the highest quality trials using exponential weights with temperature .08. "
               "Compare binary reward, shuffled and pooled updates, omitting each entire TT568 parent in "
               "turn. Recheck all original TT657 labels exactly. Count current legal, legal with setup >=1 m, "
               "and original successes lost. Only altered training targets see the nominal simulation.",
        gate="For TT571 test need >=133/148 paid, <=3 losses, at least 6 more paid strokes above the setup "
             "threshold versus unchanged, and greater mean combined reward than every control. Require "
             "corresponding measured improvement in live play before adopting a shaping objective."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def reward(ok,placement):
    return np.asarray(ok,dtype=float)*(1.+.3*np.clip((np.array(placement)-.3)/(TARGET-.3),0.,1.))


def lesson(changes,values):
    values = np.asarray(values,dtype=float)
    w = np.exp((values-values.max())/.08)
    return (w/w.sum())@changes


def placements(grader,row,actor,limits,changes):
    k,q,ref = D.packet(row)
    prev = np.array(row["history"][D.T.WINDOW-1]["q"])
    drive = actor.opt.predict(k[:6]).reshape(3,10,5)[2]
    moves = M.modify(drive,changes)
    D.T.fast.load_state(grader,row["history"],D.T.WINDOW)
    sim = grader.engine.predict
    original = sim.trajectories
    labels = []
    def observe(*args,**kwargs):
        out = original(*args,**kwargs)
        labels.append(out[1])
        return out
    with patch.object(sim,"trajectories",observe):
        loss,ok,_,_ = F.score(grader,moves,actor.gain,q,prev,ref,limits[0])
    scores, = labels
    placement = np.where(ok,scores[:,7]-abs(scores[:,6]),0.)
    assert np.isfinite(placement).all()
    return dict(legal=ok.tolist(),placement=placement.tolist(),reward=reward(ok,placement).tolist())


def train(part):
    os.sched_setaffinity(0,{part})
    check()
    f = ROOT/f"probes-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    actor = T.Policy()
    F.compiled()
    limits = D.prior.limits()
    old = {v["i"]:v for v in _read(M.ROOT/f"practice-{part}.json.gz")["rows"]}
    out = []
    with D.E.grade_environment() as grader:
        for i,row in enumerate(D.prior.records("practice")):
            if i%4!=part:
                continue
            start = process_time()
            b = M.basis(i)
            changes = M.RADIUS*np.vstack([np.zeros(10),b,-b])
            v = placements(grader,row,actor,limits,changes)
            assert v["legal"]==old[i]["ok"]
            out.append(dict(v,i=i,k=old[i]["k"],parent=row["case"]["parent"],
                       binary=lesson(changes,v["legal"]).tolist(),full=lesson(changes,v["reward"]).tolist(),
                       cpu=process_time()-start))
    _write(f,dict(protocol=_hash(PLAN),rows=out))
    print(part,len(out),flush=True)


def memories(rows,omit):
    train = [v for v in rows if v["parent"]!=omit]
    order = np.random.default_rng(665).permutation(len(train))
    banks = (M.Memory(),M.Memory(),M.Memory())
    for r,i in zip(train,order,strict=True):
        for bank,y in zip(banks,(train[i]["full"],r["binary"],r["full"]),strict=True):
            bank.add(np.array(r["k"]),np.array(y))
    return banks,np.mean([v["full"] for v in train],axis=0)


def stats(rows):
    ok = np.array([r["legal"] for r in rows])
    p = np.array([r["placement"] for r in rows])
    r = reward(ok,p)
    return {k:dict(legal=int(y.sum()),saved=int((y&~ok[:,0]).sum()),lost=int((~y&ok[:,0]).sum()),
                   high=int((y&(v>=1.)).sum()),combined=float(w.mean()))
            for k,y,v,w in zip(ROLES,ok.T,p.T,r.T,strict=True)}


def report():
    check()
    files = [ROOT/f"probes-{i}.json.gz" for i in range(4)]
    source = []
    for f in files:
        z = _read(f)
        assert z["protocol"]==_hash(PLAN)
        source.extend(z["rows"])
    source.sort(key=lambda v:v["i"])
    assert [v["i"] for v in source]==list(range(148))
    limits = D.prior.limits()
    actor = T.Policy()
    F.compiled()
    rows = []
    with D.E.grade_environment() as grader:
        start = process_time()
        fit = {parent:memories(source,parent) for parent in {v["parent"] for v in source}}
        for s,row in zip(source,D.prior.records("practice"),strict=True):
            k = D.packet(row)[0][:6]
            assert s["parent"]==row["case"]["parent"] and s["k"]==k.tolist()
            banks,avg = fit[s["parent"]]
            moves = np.array([np.zeros(10),avg]+[b.read(k) for b in banks])
            v = placements(grader,row,actor,limits,moves)
            assert v["legal"][0]==s["legal"][0] and abs(v["placement"][0]-s["placement"][0])<1.e-10
            rows.append(dict(v,i=s["i"],moves=moves.tolist()))
    result = stats(rows)
    a = result["placement"]
    advance = a["legal"]>=133 and a["lost"]<=3 and a["high"]>=result["base"]["high"]+6 and all(
        a["combined"]>result[k]["combined"] for k in ROLES[:-1])
    f = ROOT/"omitted.json.gz"
    _write(f,dict(rows=rows,protocol=_hash(PLAN)))
    p = np.array([s["placement"] for s in source])
    out = dict(stats=result,advance=advance,any_high=int((p>=1.).any(1).sum()),
               train_cpu=sum(v["cpu"] for v in source),test_cpu=process_time()-start)
    print(out)
    _write(ROOT/"summary.json",dict(out,protocol=_hash(PLAN),files={x.name:_hash(x) for x in files+[f]}))


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","report","0","1","2","3"])
    v = ap.parse_args().mode
    if v=="design":
        design()
    elif v=="report":
        report()
    else:
        train(int(v))
