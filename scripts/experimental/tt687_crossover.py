"""Which component of an actual neighboring observation disrupts a learned repair?"""
import sys
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial.distance import cdist

from . import tt686_continual_repair as L
from .tt4_transfer_trial import _read,_write,_hash

D,F,T = L.D,L.F,L.T
ROOT = Path("artifacts/tt687_crossover")
PLAN = ROOT/"protocol.json"
A = L.ROOT/"skills-0.npz"


def nearest(rows,left,right):
    def keys(ids):
        return np.stack([L.V.L.key(rows[i]["history"][24]["x"]) for i in ids])
    d = cdist(keys(left),keys(right))
    return [(i,right[j],float(d[n,j])) for n,(i,j) in enumerate(zip(left,d.argmin(1),strict=True))]


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = L.check()
    r = _read(L.ROOT/"summary.json")
    assert r["local"] and not r["forward"] and r["protocol"]==_hash(L.PLAN)
    assert _read(L.ROOT/"stage-0.json.gz")["skills"]==_hash(A)
    files = [Path(__file__),Path(L.__file__),L.PLAN,A,L.ROOT/"summary.json",L.ROOT/"stage-0.json.gz",
             L.A.C.B.BANK,T.MODEL,T.PLAN,Path(F.F.__file__)]
    pairs = nearest(_read(L.A.C.B.BANK)["rows"],*p["steps"])
    _write(PLAN,dict(pairs=pairs,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Freeze the TT686 policy after A. Pair each shot A with the nearest optical B sight "
               "before grading, repeats allowed. Cross each optical packet with each starting body in "
               "TT656 rehearsal. Compare TT655, TT686 and a diagnostic that always applies the "
               "correction learned on A to the appropriate TT655 prediction. Count paired legal "
               "changes across all shots and among the original 23 prior failures repaired by TT686. "
               "Changing body includes its 24 earlier controller samples, keeping the optical packet "
               "at the actual decision. Crossed inputs need not be jointly attainable. The partner "
               "identity is supplied only to the evaluator and forced-correction diagnostic.",
        gate="Attribute the dominant loss of repair to a single factor only if at least half the "
             "23 repairs survive one change alone and no more than a quarter survive the other. "
             "Require >=5 additional net repairs from forcing the stored correction over TT686 "
             "on actual B packets before considering a stronger retrieval mechanism. No deployment."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def restore():
    mem = L.Memory()
    with np.load(A) as z:
        mem.x,mem.c,mem.inv = z["x0"],z["c0"],z["inv0"]
    return mem


def cross(g,actor,mem,stride,rows):
    x = np.array([r["history"][24]["x"] for r in rows])
    keys = [L.V.L.key(v) for v in x]
    prior = [actor.opt.predict(k)[-50:] for k in keys]
    d = [mem.delta(k) for k in keys]
    outcomes = []
    for row in rows:
        _,body = L.prepare(g,row)
        twin = g.engine.twin
        out = []
        for y,b,c in zip(x,prior,d,strict=True):
            twin.ball[:] = y[:3]
            twin.velocity[:] = y[3:]
            out.append(L.grade(g,actor,body,stride,[b,b+c,b+d[0]]))
        outcomes.append(out)
    return np.array(outcomes)


def comparison(x):
    return dict(legal=x.sum(0).tolist(),gain=(~x[:,:1]&x).sum(0).tolist(),
                loss=(x[:,:1]&~x).sum(0).tolist())


def run():
    p = check()
    rows = _read(L.A.C.B.BANK)["rows"]
    mem,actor,stride = restore(),T.Policy(),D.prior.limits()[0]
    F.F.compiled()
    out = []
    with D.E.grade_environment() as g:
        start = process_time()
        for i,j,_ in p["pairs"]:
            assert rows[i]["case"]["parent"]!=rows[j]["case"]["parent"]
            out.append(cross(g,actor,mem,stride,[rows[i],rows[j]]))
        cpu = process_time()-start
    z = np.stack(out)
    v = _read(L.ROOT/"stage-0.json.gz")
    np.testing.assert_allclose(z[:,0,0,:2],np.array(v["probes"])[:,0,:2],rtol=0,atol=1.e-7)
    np.testing.assert_array_equal(z[:,:,0,1],z[:,:,0,2])
    f = ROOT/"outcomes.npz"
    np.savez_compressed(f,scores=z)
    ok = z[:,:,:,:,1].astype(bool)
    fixed = ~ok[:,0,0,0]&ok[:,0,0,1]
    assert fixed.sum()==23
    result = {}
    for k,a,b in (("original",0,0),("different_body",1,0),("different_ball",0,1),("both",1,1)):
        result[k] = dict(all=comparison(ok[:,a,b]),repairs=comparison(ok[fixed,a,b]))
    s,t = [result[k]["repairs"]["gain"][1] for k in ("different_body","different_ball")]
    gains = result["both"]["repairs"]["legal"]
    info = dict(protocol=_hash(PLAN),results=_hash(f),cpu=cpu,distinct=len({r[1] for r in p["pairs"]}),
                diagnostic=result,dominant=max(s,t)>=12 and min(s,t)<=5,retrieval=gains[2]>=gains[1]+5)
    print(info)
    _write(ROOT/"summary.json",info)


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run()
