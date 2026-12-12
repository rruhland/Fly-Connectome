"""Learn direct action changes from the resulting flight changes around the student's own actions."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import os
import numpy as np

from . import tt643_report as audit
from .tt4_transfer_trial import _read, _write, _hash

T = audit.T
E = T.E
ROOT = Path("artifacts/tt644_effect_learning")
PLAN = ROOT/"protocol.json"
CAL = T.A.receipts.rails.CALIBRATION
DURATION = 4
RADIUS = .22
SEED = 64421


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = T.check()
    summary = T.ROOT/"summary.json"
    assert _read(summary)["advance"]
    sources = [Path(__file__),T.PLAN,summary,CAL,Path(audit.__file__),Path(E.__file__),
               *[T.path(g) for g in p["games"]]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in sources},
        method="Only TT568 supplies practice. At cue+10 compute five signed paired responses of the learner's "
               "own recorded control sequence. Add +/-0.22 to each of four consecutive signed controls for one "
               "joint, retaining all other student rates. Grade in TT641 with no teacher motion. Use measured "
               "changes of projected lateral and longitudinal landing to teach a linear public-context to "
               "five-joint correction. Use successful shots to estimate goal and preserve prior performance. "
               "Keep misses as corrective examples. Compare to constant and mismatched effects. Test every "
               "eligible TT571 transfer case once with the signed future controls supplied only to the training "
               "grader. Successful screening requires subsequent native learner feedback tests.",
        gate="Require >=4 net gains over unmodified nominal on transfer, <=4 nominal losses, lower projected "
             "landing error than nominal, and more nominal legal returns than both constant and shuffled. "
             "Do not claim live gains from fixed-suffix scores. If failed, report the contribution of "
             "unreachable or contactless errors and stop this update."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    T.check()
    return p


def records(role):
    for f,z in audit.records(T.check(),role):
        for r in z["rows"]:
            if r["eligible"]:
                yield r


def skill_key(row):
    h = row["history"]
    v = h[T.WINDOW]
    return E.T.J.key(v["x"],v["q"],v["ref"],h[T.WINDOW-1]["q"])


def paths(row,changes,limits):
    ref = np.array(row["history"][T.WINDOW]["ref"])
    u = np.array(row["actions"])
    controls = np.tile(u,(len(changes),1,1))
    controls[:,:DURATION,:5] = np.clip(u[None,:DURATION,:5]+changes[:,None,:],-.8,.8)
    return np.array([T.fast.nominal.goals(ref,a,*limits) for a in controls])


def observe(grader,row,changes,limits):
    T.fast.load_state(grader,row["history"],T.WINDOW)
    goals = paths(row,changes,limits)
    loss,legal,_,_,feedback = grader.trial(goals,long=True)
    assert bool(legal[0])==row["grade"]["ok"][0]
    np.testing.assert_allclose(loss[0],row["grade"]["loss"][0],rtol=0,atol=1.e-9)
    assert np.isfinite(feedback).all()
    return dict(loss=loss.tolist(),legal=legal.tolist(),feedback=feedback.tolist())


def landing(feedback):
    # Ballistic projection used by TT38's nominal cost, no native measurement.
    f = np.array(feedback)
    v,p = f[...,2:5],f[...,5:8]
    z = np.sqrt(np.maximum(0.,v[...,2]**2+19.62*(p[...,2]-.779)))
    time = .94*np.maximum(.01,(v[...,2]+z)/9.81)
    point = (p[...,:2]+v[...,:2]*time[...,None])
    return np.clip(point,[-1.5,-.8],[1.5,2.2]),f[...,1]>0


def responses(feedback):
    y,valid = landing(feedback)
    mask = valid[1:6]&valid[6:]
    effect = .5*(y[1:6]-y[6:])
    effect[~mask] = 0
    # One lost grasp or contact branch should not set the scale of the regression.
    effect /= np.maximum(1.,np.linalg.norm(effect,axis=1)/.65)[:,None]
    return y[0],bool(valid[0]),effect.T


def limits():
    return np.array(_read(CAL)["rows"][0]["record"]["calibration"])


def run(part):
    os.sched_setaffinity(0,{part})
    check()
    f = ROOT/f"practice-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    changes = np.vstack([np.zeros(5),RADIUS*np.eye(5),-RADIUS*np.eye(5)])
    samples = []
    rails = limits()
    with E.grade_environment() as grader:
        for i,row in enumerate(records("practice")):
            if i%4!=part:
                continue
            start = process_time()
            v = observe(grader,row,changes,rails)
            samples.append(dict(v,i=i,cpu=process_time()-start,case=row["case"],key=skill_key(row).tolist()))
    _write(f,dict(protocol=_hash(PLAN),samples=samples))
    print(part,len(samples),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    arg = ap.parse_args().mode
    design() if arg=="design" else run(int(arg))
