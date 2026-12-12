"""Read the historical training referee's physical feedback on a joint drive."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import mujoco
import numpy as np
from . import tt1005_stroke_observations as F
from .tt4_transfer_trial import _hash, _read, _write

H, C = F.H, F.H.C
ROOT = Path('artifacts/tt1035_teacher_feedback')
PLAN = ROOT/'protocol.json'
RECORD = ROOT/'feedback.npz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__), Path(F.__file__), F.PLAN, F.FIXTURE, F.TEST, F.ROOT/'summary.json', F.ROOT.parent/'tt1008_dilation/summary.json',
             Path(C.__file__), C.L.F.CPP]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Measure the original historical TT969 unusual approaches starting at +6 in '
        'the same isolated official practice scorer as TT1005. Capture offset and exit '
        'for teacher training only. Check all labels match TT1005 before reuse.'))


def measure(sim, args, drives):
    """Nothing here is available to a player. A training teacher gets scored practice shots."""
    gain,q,prev,ref,stride = args
    n = len(drives)
    params = np.r_[q[:5],prev[:5],ref[:5],stride[:5],gain.ravel()]
    buf = np.zeros((n,120,6))
    buf[:,:C.N,:5] = drives
    buf.reshape(n,-1)[:,6*C.N:6*C.N+len(params)] = params
    feedback = np.zeros((n,9))
    approach = np.zeros((n,19))
    with patch.object(sim,'trial', C.compiled()):
        rates,y = sim.trajectories(buf,C.L.P.AIM,C.N*C.L.P.DT,feedback=feedback,approaches=approach)
    _, legal = C.C.objective(y,feedback)
    return dict(legal=legal, approach=approach, exit=feedback,
                landing=np.nan_to_num(y[:,3:6]), rates=rates[:,:C.N,:5])


def replay(trial):
    a = F.referee()
    with np.load(F.TEST) as f:
        public,gain,stride = f['public'],f['gain'],f['stride']
    with np.load(F.FIXTURE) as f:
        states,flags,prior = f['opaque'],f['received'],f['prior']
    with H.U.Y.course(a), H.S.C.NEAR.local.partner.enabled([]):
        sim = H.A.L.F.native.Rollout(a,1)
        for i,x in enumerate(public):
            mujoco.mj_setState(a.model,a.data,states[i],F.SPEC)
            a._received_bounce = bool(flags[i])
            args = (gain,x[-1,6:12],x[-2,6:12],x[-1,12:],stride)
            np.testing.assert_array_equal(a.joints,args[1])
            trial(i,prior[i],args,lambda d:measure(sim,args,d))


def run():
    plan = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in plan['pins'].items())
    start = process_time()
    rows = []
    replay(lambda i,d,args,score: rows.append(score(d[None])))
    data = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    with np.load(F.FIXTURE) as f:
        log = f['legal']
    agree = int((data['legal']==log).sum())
    old = _read(F.ROOT.parent/'tt1008_dilation/summary.json')
    np.testing.assert_array_equal(data['legal'],old['prior'])
    assert agree == _read(F.ROOT/'summary.json')['agreement']
    np.savez_compressed(RECORD,**data)
    s = dict(protocol=_hash(PLAN),record=_hash(RECORD),agree=agree,missed=np.where(~log)[0].tolist(),
             cpu=process_time()-start)
    _write(ROOT/'summary.json',s)
    print(s)


if __name__=='__main__':
    for option in sys.argv[1:]:
        globals()[option]()
