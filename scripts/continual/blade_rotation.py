"""CL059. Counter-rotate a differently mounted blade using a bounded wrist action."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import payload, body_transfer as base
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl059_blade_rotation')
PLAN = ROOT/'PROTOCOL.md'
ANGLES = np.array([0.,.12,-.12])


def tapes(s,ref,limits,pose,eta,z):
    return np.concatenate([s.T.motion(ref,limits,np.asarray(pose)-np.eye(5)[4]*angle,eta,z)
                           for angle in ANGLES])


def check_model(model,angle):
    from scipy.spatial.transform import Rotation
    q = model.geom('learner_racket').quat
    n = Rotation.from_quat(np.roll(q,-1)).as_matrix()[:,2]
    base_normal = np.sqrt(.5)*np.array([1.,1.,0.])
    np.testing.assert_allclose(Rotation.from_rotvec([0.,0.,-angle]).apply(n),base_normal,atol=2.e-7)
    np.testing.assert_allclose(model.joint('learner_wrist_roll').axis,[0.,0.,1.])
    np.testing.assert_allclose(model.body('learner_paddle').mass,[.115])
    return dict(normal=n.tolist(),inertia_quat=model.body('learner_paddle').iquat.tolist())


def run(role):
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t, tt2052_policy_transfer as s
    from scripts.experimental import tt19_so101 as body
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    angle = ANGLES[role]
    with patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+angle):
        a,m,sim = t.L.setup(0)
    settings = check_model(a.model,angle)
    assert settings==check_model(sim.model,angle)
    guard = ArmClearance(a.model)
    meta = _read(base.ROOT/'cases.json')
    assert all(digest(k)==h for k,h in meta['pins'].items())
    with np.load(base.DATA) as f:
        old = dict(f)
    _,_,optics,_ = s.F.E.bank()
    motor,_ = s.models()
    items = payload.groups(t,s,m)
    records = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for i,((r,p,w,c,latch),row) in enumerate(zip(items,meta['rows'],strict=True)):
            assert row['prefix']==r['prefix']
            tick = w['ticks'][0]
            q,eta = s.K.predict(tick['x'],optics)
            z = s.L.infer(s.W.key([tick],None,0),motor)[0]
            np.testing.assert_array_equal(z,old['z'][i,-1])
            u = tapes(s,tick['ref'],m.limits,q,eta,z)
            assert u.shape==(3,32,5) and abs(u).max()<=.8
            np.testing.assert_array_equal(u[0],s.T.motion(tick['ref'],m.limits,q,eta,z)[0])
            c.restore(a)
            assert not guard.violations(a.data,update=False)
            obs = s.D.score(a,sim,c,latch,u)
            y = obs['legal'].astype(bool)
            stress = np.zeros((3,2),bool)
            if y.any():
                for k,dz in enumerate((-.001,.001)):
                    shifted = t.A.shifted(a,c,dz)
                    stress[y,k] = s.D.score(a,sim,shifted,latch,u[y])['legal']
            if role==0:
                np.testing.assert_array_equal(y[0],old['win'][i,0,-1])
                np.testing.assert_array_equal(stress[0],old['stress'][i,0,-1])
            records.append(dict(win=y,stress=stress,approach=obs['approach'],departure=obs['exit'],tape=u))
            if i%50==0:
                print(role,i,round(process_time()-start,2),flush=True)
    data = ROOT/f'rotation-{role}.npz'
    np.savez_compressed(data,**{k:np.stack([d[k] for d in records]) for k in records[0]})
    files = [data,PLAN,Path(__file__),Path(payload.__file__),base.DATA,base.ROOT/'cases.json',
             Path(body.__file__),Path(s.D.__file__),Path(s.T.__file__),Path(s.L.__file__),s.L.DATA]
    _write(data.with_suffix('.json'),dict(angle=float(angle),settings=settings,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()


if __name__=='__main__':
    run(int(sys.argv[1]))
