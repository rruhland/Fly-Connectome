"""One-pass nominal practice for direct joint feedback. Never loaded by a deployed policy."""
from argparse import ArgumentParser
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np
from . import tt655_factored_feedback as T, tt29_rally_physics as native
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt656_feedback_rollout")
PLAN = ROOT/"protocol.json"
CPP = Path(native.__file__).with_name("tt29_rally_rollout.cpp")
P = T.D.E.nominal
# A separate compiled variant changes only the actuator input, using the unused
# tail of each 80-frame goal buffer for the observed history, rails and gain.
INITIAL = """
            const double *params = goals + static_cast<size_t>(i) * frames * 6 + 60;
            const double *gain = params + 20;
            double previous[5], reference[6];
            std::copy(params + 5, params + 10, previous);
            std::copy(params + 10, params + 15, reference);
            reference[5] = d->ctrl[active[5]];
"""
FEEDBACK = """
                if (t < 10) {
                    double obs[15];
                    for (int j=0; j<5; ++j) {
                        const int joint = model->actuator_trnid[2 * active[j]];
                        double q = t ? d->qpos[model->jnt_qposadr[joint]] : params[j];
                        obs[j] = q;
                        obs[5+j] = q - previous[j];
                        obs[10+j] = reference[j] - q;
                        previous[j] = q;
                    }
                    for (int j=0; j<5; ++j) {
                        const int motor = active[j];
                        double y = 0.;
                        for (int l=0; l<15; ++l) y += gain[15*j+l] * obs[l];
                        double u = goals[(static_cast<size_t>(i)*frames+t)*6+j] - y;
                        reference[j] = std::clamp(reference[j] + params[15+j]*std::clamp(u,-.8,.8),
                                                  low[motor],high[motor]);
                    }
                }
"""


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    T.check()
    files = [Path(__file__),Path(T.__file__),Path(native.__file__),CPP,T.PLAN,T.MODEL,
             T.ROOT/"practice.json",*sorted(T.ROOT.glob("practice-*.json.gz"))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Compile the TT29 rollout in a private temporary directory with one causal TT655 reference "
               "update before issuing each step. Supply the original public starting packet. No changes to "
               "court dynamics, calibration, contacts or the nominal scoring rule. Check both feedback "
               "policies on all 148 TT568 public windows against TT655 repeated prefix reissue.",
        gate="Require all 296 legal labels identical, max absolute loss difference <=1e-7, all measured "
             "commands matching the Python calculation to 1e-9 and at least twice the throughput of "
             "TT655 for replaying the same two feedback policies. Exclude setup and compilation."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def inject(src):
    loop = "            for (int t = 0; t < frames && !fault; ++t) {"
    action = "std::clamp(goals[k], low[motor], high[motor])"
    if src.count(loop)!=1 or src.count(action)!=1:
        raise ValueError("The pinned TT29 actuator loop changed")
    return src.replace(loop,INITIAL+loop+FEEDBACK).replace(action,"reference[j]")


@lru_cache(maxsize=1)
def compiled():
    package = Path(mujoco.__file__).parent
    library = next(package.glob("libmujoco.so.*"))
    with TemporaryDirectory(prefix="tt656-practice-") as tmp:
        out = Path(tmp)/"control.so"
        src = Path(tmp)/"control.cpp"
        src.write_text(inject(CPP.read_text()))
        subprocess.run(["c++","-std=c++17","-O3","-ffp-contract=off","-shared","-fPIC","-fopenmp",
                        "-I",str(package/"include"),str(src),str(library),f"-Wl,-rpath,{package}","-o",str(out)],
                       check=True)
        f = ctypes.CDLL(str(out)).trial_strokes_v5
        f.argtypes = native._native_trials()[0].argtypes
        f.restype = None
        return f


def score(grader,drives,gain,q,prev,ref,stride,*,traces=False):
    sim = grader.engine.predict
    n = len(drives)
    drives = np.asarray(drives)
    if (drives.shape!=(n,10,5) or gain.shape!=(5,15) or len(sim.axes)!=6 or sim.side!=1
            or not np.isfinite(drives).all() or n==0):
        raise ValueError("Expected finite TT655 trajectories and six near actuators")
    params = np.r_[q[:5],prev[:5],ref[:5],stride[:5],gain.ravel()]
    frames = P.HORIZON+P.TAIL
    buffer = np.zeros((n,frames,6))
    buffer[:,:10,:5] = drives
    buffer.reshape(n,-1)[:,60:60+len(params)] = params
    feedback = np.zeros((n,9))
    record = np.full((n,frames,17),np.nan) if traces else None
    with patch.object(sim,"trial",compiled()):
        _,y = sim.trajectories(buffer,P.AIM,P.HORIZON*P.DT,feedback=feedback,traces=record)
    loss,legal = P.cost(y,feedback)
    assert np.isfinite(loss).all()
    return loss,legal,record,feedback


def test():
    check()
    expected = {v["i"]:v for j in range(4) for v in _read(T.ROOT/f"practice-{j}.json.gz")["rows"]}
    actor = T.Policy()
    limits = T.D.prior.limits()
    stride,lo,hi = limits
    compiled()
    errors,checks,changed = [],[],0
    with T.D.E.grade_environment() as g:
        for i,row in enumerate(T.D.prior.records("practice")):
            start = process_time()
            k,q,ref = T.D.packet(row)
            prev = np.array(row["history"][T.D.T.WINDOW-1]["q"])
            y = actor.read(k,q)
            T.D.T.fast.load_state(g,row["history"],T.D.T.WINDOW)
            loss,ok,trace,_ = score(g,[y[r] for r in T.ROLES[3:]],actor.gain,q,prev,ref,stride,traces=True)
            checks.append(process_time()-start)
            errors.extend(np.abs(loss-np.array(expected[i]["loss"][3:])).tolist())
            assert ok.tolist()==expected[i]["legal"][3:]
            for r,obs in zip(T.ROLES[3:],trace,strict=True):
                v,last = ref,prev
                for j in range(10):
                    now = obs[j,6:11] if j else q
                    if not np.isfinite(obs[j]).all():
                        break
                    u = actor.act(r,y[r][j],now,last,v,limits)
                    v = np.clip(v+stride*u,lo,hi)
                    np.testing.assert_allclose(v,obs[j,11:17],atol=1.e-9,rtol=0.)
                    changed += 1
                    last = now
    assert len(errors)==296
    cpu = sum(checks)
    prior = _read(T.ROOT/"practice.json")["cpu"]
    out = dict(protocol=_hash(PLAN),labels=len(errors),controls=changed,max_error=max(errors),cpu=cpu,
               prior=prior,passed=max(errors)<=1.e-7 and 2*cpu<=prior)
    _write(ROOT/"summary.json",out)
    print(out)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","test"])
    design() if ap.parse_args().mode=="design" else test()
