"""CL422. Evaluator-only native intervention before the table bounce."""
from pathlib import Path
from time import process_time
import os
import sys
import mujoco
import numpy as np
from . import motion_tempo_trials as prior
from .motion_tempo_trials import job,evaluator,digest,_read,_write

ROOT = Path('artifacts/cl422_spin_exchange')
ROLES = ('actual','donor','zero','median')


def change(a,long,s,spin):
    # The free joint stores angular velocity in the local frame.
    quat = a.data.qpos[a._ball_joint+3:a._ball_joint+7]
    inv = quat*np.array([1.,-1.,-1.,-1.])
    local = np.empty(3)
    mujoco.mju_rotVecQuat(local,np.asarray(spin),inv)
    a.data.qvel[a._ball_dof+3:a._ball_dof+6] = local
    np.testing.assert_allclose(a.spin,spin,atol=1.e-9,rtol=0.)
    cut = long.P.cache._Cut.capture(a,())
    assert 0<np.count_nonzero(cut.state!=s['state'])<=3
    return dict(s,state=cut.state)


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    path = prior.ROOT/f'case-{slot}.json.gz'
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    files = {ROOT/'PROTOCOL.md',Path(__file__),path,Path(prior.__file__),Path(long.P.cache.__file__)}
    files.update(Path(k) for k in d['pins'])
    samples,_ = prior.load(slot,files)
    a,hand,sim,stock,guard = job.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        def restore(s):
            r = job.access.relocate(a,s,hand,long,np.zeros(3))
            np.testing.assert_array_equal(r['state'],s['state'])
            assert not guard.violations(a.data,update=False)
            return a.spin.copy()
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            spins = np.stack([restore(v[3]) for v in samples])
            for n,((i,j,uid,s,h,sign),ref) in enumerate(zip(samples,d['rows'],strict=True)):
                assert (i,j,uid)==(ref['i'],ref['leg'],ref['id'])
                donor = (n+len(spins)//2)%len(spins)
                interventions = [spins[n],spins[donor],np.zeros(3),np.median(spins,axis=0)]
                u = np.array(ref['commands'][:1])
                outcomes,branches = [],0
                for k,spin in enumerate(interventions):
                    np.testing.assert_array_equal(restore(s),spins[n])
                    state = change(a,long,s,spin) if k else s
                    record = evaluator.observe(t,long,a,sim,hand,state,u,face)
                    outcomes.extend(record['outcomes'])
                    branches += record['branches']
                assert outcomes[0]==ref['outcomes'][0]
                rows.append(dict(i=i,leg=j,id=uid,spins=np.stack(interventions).tolist(),donor=donor,
                                 outcomes=outcomes,branches=branches))
                print(slot,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
