"""Learn which movement of the same direct readout centers the ball on the paddle."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import os
import numpy as np

from . import tt645_independent_finish as D, tt646_legal_region as before
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt647_centering")
PLAN = ROOT/"protocol.json"
P = D.E.nominal
SCALE = np.array([.05,.07,.05])/[.16,.31,.12]
ROLES = ("current","corrected","constant","shuffle")
SEED = 64701


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    before.check()
    past = before.ROOT/"summary.json"
    assert not _read(past)["advance"]
    paths = [Path(__file__),Path(D.__file__),D.PLAN,D.ROOT/"summary.json",past,before.PLAN,
             Path(P.__file__),Path("scripts/experimental/tt29_rally_rollout.cpp"),D.E.fit.MODEL]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="TT645 prior gives a local affine map. The three slopes for visible ball position span "
               "coordinated movements across all ten ticks and joints. During practice only, measure the "
               "effect of each positive and negative displacement on the tangential ball-to-paddle offset "
               "at first contact or closest approach in the nominal model. Regress a public-context to direct "
               "movement shift using signed changes. Compare a constant and shuffled effects. No changed "
               "perception, teacher command target or trial during deployment.",
        gate="Need >=12/23 nominal practice faults with a legal alternative, and median minimum separation on "
             "the 23 faults improved by at least 10 mm. For transfer require >=6 net new legal, <=4 lost, "
             "fewer >70 mm cases, better than constant and shuffled. Recheck native with live TT553 preparation "
             "before accepting. These are repeated historical development panels."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    before.check()
    return p


def directions(prior,k):
    dist,i = prior.tree.query(k,k=80)
    z = np.column_stack([np.ones(len(i)),prior.x[i]-k])
    w = 1./np.maximum(dist,.12)**2
    design = z.T*(w/w.sum())
    reg = np.diag(np.r_[0.,np.full(len(k),.025)])
    coef = np.linalg.solve(design@z+reg,design@prior.y[i])
    return coef[0].reshape(D.N,5),(SCALE[:,None]*coef[1:4]).reshape(3,D.N,5)


def score(grader,paths):
    # Use the same nominal evaluator as TT641, requesting an extra
    # training-only closest-approach record from its isolated body.
    goals = np.array([P.tail(g,P.HORIZON+P.TAIL) for g in paths])
    f = np.zeros((len(paths),9))
    a = np.empty((len(paths),19))
    _,y = grader.engine.predict.trajectories(goals,P.AIM,P.HORIZON*P.DT,feedback=f,approaches=a)
    loss,ok = P.cost(y,f)
    valid = np.isfinite(a).all(1)
    delta = a[:,1:4]-a[:,4:7]
    normal = a[:,7:10]
    tangent = delta-(normal*delta).sum(1,keepdims=True)*normal
    assert np.isfinite(f).all() and np.isfinite(loss).all()
    return dict(legal=ok.tolist(),loss=loss.tolist(),distance=f[:,0].tolist(),observed=valid.tolist(),
                tangent=np.where(valid[:,None],tangent,0.).tolist(),hit=np.where(valid,a[:,18],0.).tolist())


def trial(row,grader,expert,limits,weights):
    k,q,ref = D.packet(row)
    base,basis = directions(expert,k)
    targets = base+np.einsum("nk,kij->nij",weights,basis)
    goals = np.stack([D.achievable(v,q,ref,limits) for v in targets])
    D.T.fast.load_state(grader,row["history"],D.T.WINDOW)
    return dict(score(grader,goals),k=k.tolist())


def run(part):
    os.sched_setaffinity(0,{part})
    check()
    f = ROOT/f"practice-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    basis = D.Basis()
    limits = D.prior.limits()
    archived = _read(D.ROOT/f"fold-{part}.json.gz")
    old = {v["i"]:v for v in archived["rows"] if v["mode"]=="practice"}
    weights = np.vstack([np.zeros(3),np.eye(3),-np.eye(3)])
    rows = []
    with D.E.grade_environment() as grader:
        for i,row in enumerate(D.prior.records("practice")):
            if i%4!=part:
                continue
            start = process_time()
            v = trial(row,grader,basis.expert,limits,weights)
            assert v["legal"][0]==old[i]["ok"][1]
            np.testing.assert_allclose(v["loss"][0],old[i]["loss"][1],rtol=0,atol=1e-9)
            rows.append(dict(v,i=i,cpu=process_time()-start))
    _write(f,dict(protocol=_hash(PLAN),rows=rows))
    print(part,len(rows),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    arg = ap.parse_args().mode
    design() if arg=="design" else run(int(arg))
