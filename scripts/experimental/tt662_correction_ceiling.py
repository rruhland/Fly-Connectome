"""How much of the missing teacher drive is needed? Is the residual reusable on another trajectory?"""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import os
import numpy as np

from . import tt660_flight_transfer as L
from .tt4_transfer_trial import _read, _write, _hash

T,D,F = L.T,L.D,L.F
ROOT = Path("artifacts/tt662_correction_ceiling")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"residuals.npz"
ROLES = ("direct","quarter","half","teacher","early","late","first","nearest","shuffled","smooth")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = D.E.fit.check()
    L.check()
    games = [g for g in p["games"] if g["index"] in D.E.T.HELD]
    files = [Path(__file__),T.MODEL,T.PLAN,F.PLAN,Path(F.__file__),L.PLAN,L.ROOT/"summary.json",
             Path(D.E.T.__file__),*[Path(g["file"]) for g in games]]
    _write(PLAN,dict(games=games,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Return to the four TT640 teacher-prepared releases only. Grade direct ten-tick TT655 "
               "feedback vs hindsight interpolation toward the actual demonstration drive, including just "
               "the first or second five ticks, and just the first tick. Test whether a correction from the "
               "closest optical key transfers. Each of the 960 donors uses a residual computed without its "
               "own parent game. Compare shuffled correction and smooth residual over 80 neighbors. Grading "
               "starts at the same public packet and ends in a reference hold in every arm. Only retrospective "
               "diagnostic arms see their own desired answer. No native or online performance claims.",
        gate="If the exact teacher drive cannot score >=97 percent, test the representation or reconstruction "
             "before fitting. If half of the true correction scores >=96 percent, look for partial corrections. "
             "If early or late alone reaches 96 percent concentrate effort there. Reuse residuals directly only "
             "on >=6 net gains vs direct with <=4 losses and beating shuffled. Count by release."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def fit():
    start = process_time()
    with np.load(T.MODEL) as z,np.load(L.BANK) as a:
        x,truth = z["x"][:,:6],z["values"][:,2]
        group = a["group"]
        np.testing.assert_allclose(a["drive"][:,3],truth,rtol=0,atol=1.e-12)
    residual = np.empty_like(truth)
    for g in np.unique(group):
        others = group!=g
        bank = D.E.T.J.Prior(x[others],truth[others])
        pred = np.stack([bank.predict(k).reshape(10,5) for k in x[~others]])
        residual[~others] = truth[~others]-pred
    np.savez_compressed(MODEL,x=x,group=group,y=residual,shuffle=np.random.default_rng(662).permutation(len(x)))
    _write(ROOT/"fit.json",dict(protocol=_hash(PLAN),bank=_hash(MODEL),cpu=process_time()-start))


def variants(base,truth,nearest,shuffle,smooth):
    delta = truth-base
    early = delta.copy()
    early[5:] = 0
    first = delta.copy()
    first[1:] = 0
    return np.stack([base,base+.25*delta,base+.5*delta,truth,base+early,truth-early,base+first,
                     base+.5*nearest,base+.5*shuffle,base+.5*smooth])


def run(part):
    os.sched_setaffinity(0,{part})
    p = check()
    meta = _read(ROOT/"fit.json")
    assert meta["protocol"]==_hash(PLAN) and meta["bank"]==_hash(MODEL)
    f = ROOT/f"practice-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    actor = T.Policy()
    stride = D.prior.limits()[0]
    with np.load(MODEL) as z:
        y,perm = z["y"],z["shuffle"]
        correction = D.E.T.J.Prior(z["x"],y)
    F.compiled()
    rows = []
    with D.E.grade_environment() as grader:
        for g in p["games"]:
            for obs,t,j,k,path in D.E.T.examples(g):
                if j%4!=part:
                    continue
                start = process_time()
                q,prev,ref = map(np.array,(obs[t]["q"],obs[t-1]["q"],obs[t]["ref"]))
                s = np.stack([T.B.body(obs[i]["q"],obs[i-1]["q"],obs[i]["ref"]) for i in range(t,t+10)])
                u = np.diff(np.vstack([ref[:5],path[:10,:5]]),axis=0)/stride[:5]
                truth = u+s@actor.gain.T
                base = actor.opt.predict(k[:6]).reshape(3,10,5)[2]
                dist,idx = correction.tree.query(k[:6])
                smooth = correction.predict(k[:6]).reshape(10,5)
                drives = variants(base,truth,y[idx],y[perm[idx]],smooth)
                D.T.fast.load_state(grader,obs,t)
                loss,ok,_,fb = F.score(grader,drives,actor.gain,q,prev,ref,stride)
                rows.append(dict(g=g["index"],j=j,dist=float(dist),nearest=int(idx),legal=ok.tolist(),
                                 loss=loss.tolist(),feedback=fb.tolist(),cpu=process_time()-start))
    _write(f,dict(protocol=_hash(PLAN),fit=_hash(ROOT/"fit.json"),rows=rows))
    print(part,len(rows),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    if v=="design":
        design()
        fit()
    else:
        run(int(v))
