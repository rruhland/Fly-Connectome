"""Does the paid response survive removal of same-posture practice?"""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial.distance import cdist

from . import tt650_paired_inputs as T, tt645_report as old
from .tt4_transfer_trial import _read, _write, _hash

D = T.D
ROOT = Path("artifacts/tt651_response_transfer")
PLAN = ROOT/"protocol.json"
WIDTH = 2.
RIDGE = .12
ROLES = ("prior","smooth","constant","midpoint","shuffle","paired")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    history = T.ROOT/"summary.json"
    s = _read(history)
    assert s["advance"] and s["protocol"]==_hash(T.PLAN)
    files = [Path(__file__),T.PLAN,history,Path(T.__file__),D.PLAN,D.ROOT/"summary.json",
             *sorted(D.ROOT.glob("fold-*.json.gz"))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="First compare paid endpoint selection to plain interpolation of the original direct rates on "
               "all 59 TT650 lessons. Then transfer to the 67 TT571 high-influence arrivals without consulting "
               "their outcomes or training there. Apply kernel ridge to TT568 selected rate residuals at the two "
               "observations per posture, using TT629 kernel width. Include failed attempts via the least-cost "
               "selection. Compare unaltered prior, mean of two untrained sights, constant residual, center-only "
               "regression and shuffling paired residuals among postures. Low-influence movements stay unchanged. "
               "These are repeated historical development states and all results are model estimates.",
        gate="Require >=4 additional intermediate successes over unpaid interpolation on TT650. For transfer "
             "require >=4 net gains over prior, <=2 losses, beat smooth, constant, shuffled and midpoint. "
             "Otherwise stop paired regression before live games."))


def sights(row,rho,p,limits):
    k,q,ref = D.packet(row)
    x = np.array(row["history"][D.T.WINDOW]["x"])
    v = T.shift(x,np.array(rho))
    dk = np.r_[v/T.SCALE,np.zeros(len(k)-6)]
    ks = np.array([k-dk,k+dk,k])
    u = np.array([T.rates(p,a,q,ref,limits) for a in ks])
    return ks,u,v


def read(grader,h,ref,limits,commands):
    D.T.fast.load_state(grader,h,D.T.WINDOW)
    paths = [D.T.fast.nominal.goals(ref,np.clip(u,-.8,.8),*limits) for u in commands]
    loss,ok,_,_,_ = grader.trial(paths,long=True)
    assert np.isfinite(loss).all()
    return dict(loss=loss.tolist(),ok=ok.tolist())


def fit(grader,p,cases,limits):
    checked = _read(T.ROOT/"summary.json")["files"]
    examples = []
    for row,c in zip(D.prior.records("practice"),cases,strict=True):
        if not c["hard"]:
            continue
        f = T.ROOT/f'lesson-{c["i"]}.json.gz'
        assert _hash(f)==checked[f.name]
        lesson = _read(f)
        keys,u,v = sights(row,c["residual"],p,limits)
        np.testing.assert_array_equal(v,lesson["delta"])
        mean = np.array(lesson["mean"])
        slope = np.array(lesson["slope"])
        residual = np.stack([mean-slope,mean+slope,mean])-u
        results = []
        for held in lesson["test"]:
            t = held["t"]
            h = row["history"][:D.T.WINDOW+1]
            h[-1] = dict(h[-1],x=(np.array(h[-1]["x"])+t*v).tolist())
            unpaid = u[:2].mean(0)+t*(u[1]-u[0])/2
            z = read(grader,h,np.array(h[-1]["ref"]),limits,[unpaid,mean+t*slope])
            assert z["ok"][1]==held["legal"][3]
            results.append(z["ok"])
        examples.append(dict(i=c["i"],arrival=row["case"]["arrival"],x=keys,y=residual,results=results))
    return examples


def kernel(x,y):
    return np.exp(-.5*cdist(x,y,metric="sqeuclidean")/WIDTH**2)


def train(x,y):
    shape = y.shape[-2:]
    x,y = x.reshape(-1,x.shape[-1]),y.reshape(-1,np.prod(shape))
    a = np.linalg.solve(kernel(x,x)+RIDGE*np.eye(len(x)),y)
    return lambda k:(kernel(k[None,:],x)@a).reshape(shape)


def run():
    plan = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in plan["pins"].items())
    p = _read(T.PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    expert = D.Basis().expert
    limits = D.prior.limits()
    frozen = {v["i"]:v for v in old.rows() if v["mode"]=="transfer"}
    start = process_time()
    with D.E.grade_environment() as grader:
        lessons = fit(grader,expert,p["roster"]["practice"],limits)
        ids = {v["arrival"] for v in lessons}
        assert not ids.intersection(v["arrival"] for v in frozen.values())
        check = np.array([v["results"] for v in lessons])
        x = np.array([v["x"] for v in lessons])
        y = np.array([v["y"] for v in lessons])
        paired = train(x[:,:2],y[:,:2])
        center = train(x[:,2],y[:,2])
        perm = np.random.default_rng(65101).permutation(len(y))
        shuffled = train(x[:,:2],y[perm,:2])
        constant = y[:,:2].mean((0,1))
        transfer = []
        for row,c in zip(D.prior.records("transfer"),p["roster"]["transfer"],strict=True):
            if not c["hard"]:
                continue
            keys,u,_ = sights(row,c["residual"],expert,limits)
            k,q,ref = D.packet(row)
            base = u[2]
            z = read(grader,row["history"],ref,limits,[base,u[:2].mean(0),base+constant,base+center(k),
                                                      base+shuffled(k),base+paired(k)])
            orig = frozen[c["i"]]
            assert orig["arrival"]==row["case"]["arrival"] and orig["ok"][1]==z["ok"][0]
            transfer.append(dict(z,i=c["i"],arrival=orig["arrival"],parent=orig["parent"]))
    assert len(transfer)==67
    ok = np.array([v["ok"] for v in transfer])
    results = {k:dict(legal=int(val.sum()),saved=int((val&~ok[:,0]).sum()),lost=int((~val&ok[:,0]).sum()))
               for k,val in zip(ROLES,ok.T,strict=True)}
    half = check[:,:2].sum((0,1)).tolist()
    a = results["paired"]
    advance = half[1]>=half[0]+4 and a["saved"]-a["lost"]>=4 and a["lost"]<=2 and all(
        a["legal"]>results[v]["legal"] for v in ROLES[:-1])
    print(results,half,check[:,2].sum(0),advance)
    _write(ROOT/"summary.json",dict(protocol=_hash(PLAN),results=results,half=half,mid=check[:,2].sum(0).tolist(),
           advance=advance,transfer=transfer,practice=check.tolist(),cpu=process_time()-start))


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","run"])
    design() if ap.parse_args().mode=="design" else run()
