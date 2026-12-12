"""Measure how five reference changes affect predicted outgoing flight on prior paid strokes."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import numpy as np
from . import tt639_archive_model as fast, tt629_joint_projection as J
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt640_sensitive_motion")
PLAN = ROOT/"protocol.json"
HELD = (0,3,4,10)
N = 10
SHIFT = .025
SEED = 640123
ROLES = ("ordinary","weighted","shuffled")
S = fast.archive.S


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = fast.check()
    summary = fast.ROOT/"summary.json"
    assert _read(summary)["passed"]
    paths = [Path(__file__),Path(J.__file__),fast.PLAN,summary,*[Path(g["file"]) for g in p["games"]]]
    _write(PLAN,dict(games=p["games"],held=HELD,shift=SHIFT,seed=SEED,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="Use first search +10 on ordinary TT476 paid approaches with inward public packets. Hold out "
               "four complete releases. On remaining teacher demonstrations measure how a sustained signed "
               "reference displacement per joint changes nominal ball departure velocity. Use the resulting "
               "positive semidefinite metric plus identity to weight a local regression of ten reference targets. "
               "Fit the same controller with uniform weights and with shuffled metrics. All deployment uses a "
               "single associative read from public observations. No search or gradients through dynamics.",
        evaluation="On held approaches score each direct ten-tick forecast from the identical +10 sensor state "
                   "then restore the original later targets. Keep both accurate and inaccurate nominal reconstructions. "
                   "Teacher, ordinary, weighted and shuffled targets have the same suffix. Count legal, paired wins "
                   "and losses and bounded nominal loss. No real score claims.",
        gate="Advance if weighted beats both controls on nominal returns by >=3 percentage points, beats ordinary "
             "on at least three releases, and reduces bounded cost vs ordinary. Then verify on matched live arrivals. "
             "Otherwise stop this approximation."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    fast.check()
    return p


def examples(g):
    r = _read(Path(g["file"]))["record"]
    obs = r["public_demonstration"]
    for j,d in enumerate(r["placements"]["delivered"]):
        if not d["near_landed"] or not d["far_contact"] or not d["near_contact"]:
            continue
        t0 = next((s["tick"] for s in r["searches"] if d["far_contact"]["step"]<=s["tick"]<d["near_contact"]["step"]),None)
        if t0 is None:
            continue
        t = t0+fast.DELAY
        s = obs[t]
        if s["x"] is None or s["x"][4]>=-.85 or t+21>=len(obs):
            continue
        k = J.key(s["x"],s["q"],s["ref"],obs[t-1]["q"])
        path = np.asarray([v["ref"] for v in obs[t+1:t+22]])
        yield obs,t,j,k,path


def perturb(path):
    proposals = np.tile(path,(11,1,1))
    for i in range(5):
        proposals[1+2*i,:N,i] += SHIFT
        proposals[2+2*i,:N,i] -= SHIFT
    return proposals


def metric(speeds,exit_mask):
    # Unit scale is 0.35 m/s. Bound each contrast so a lost contact cannot
    # dominate arbitrarily. Missing outcomes carry no directional information.
    v = np.asarray(speeds)[1:].reshape(5,2,3)
    paired = np.asarray(exit_mask)[1:].reshape(5,2).all(1)
    delta = np.zeros((5,3))
    delta[paired] = (v[paired,0]-v[paired,1])/(2*.35)
    delta /= np.maximum(1.,np.linalg.norm(delta,axis=1)/3)[:,None]
    importance = delta@delta.T
    importance[np.diag_indices(5)] += (~paired)*3.
    return np.eye(5)+importance


def run(part):
    p = check()
    todo = [g for g in p["games"] if g["index"] not in HELD]
    # Balance by length, placing the large teacher games on distinct workers.
    sizes = _read(fast.archive.INDEX)["rows"]
    todo.sort(key=lambda g:-sizes[g["index"]]["clocks"])
    with S.C.speed.fast_court():
        fast.teacher.worker([part],"teacher")
        coach = fast.teacher.TEACHER
        for g in todo[part::4]:
            f = ROOT/f'train-{g["index"]:02}.json.gz'
            if f.exists():
                assert _read(f)["protocol"]==_hash(PLAN)
                continue
            start = process_time()
            rows = []
            for obs,t,j,k,path in examples(g):
                fast.load_state(coach,obs,t)
                loss,ok,_,_,feedback = coach.trial(perturb(path),long=True)
                mask = feedback[:,1]>0
                speeds = np.where(mask[:,None],feedback[:,2:5],0.)
                assert np.isfinite(speeds).all() and np.isfinite(loss).all()
                rows.append(dict(t=t,leg=j,k=k.tolist(),target=(path[:N,:5]-obs[t]["q"][:5]).tolist(),
                                 mask=mask.tolist(),speed=speeds.tolist(),legal=ok.tolist(),cost=loss.tolist()))
            _write(f,dict(protocol=_hash(PLAN),index=g["index"],rows=rows,cpu=process_time()-start))
            print(g["index"],len(rows),round(process_time()-start,1),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))
