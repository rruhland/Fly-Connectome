"""CL039. Separate vertical motion and blade pitch at a reference posture."""
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np
from scipy.spatial.transform import Rotation
from . import reach
from .stand import setup, relocate, verify, read, digest

ROOT = Path('artifacts/cl039_pitch')
PLAN = ROOT/'PROTOCOL.md'
BASE = reach.phase.base
GRID = np.array([(h,p) for h in (0.,.06,.12) for p in (0.,.14,-.14)])
ROTATE = Rotation.random(random_state=39001).as_matrix()


def directions(tangent):
    constraints = np.stack((tangent[2,1:4],np.ones(3)))
    raw = GRID@np.linalg.pinv(constraints).T
    # Hold the length of each matched pair equal even when one would clip.
    both = np.stack((raw,raw@ROTATE.T))
    scale = .60/np.maximum(.60,abs(both).max((0,2)))
    both *= scale[None,:,None]
    return np.pad(np.vstack((both[0],both[1,1:])),((0,0),(1,1)))


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t, tt2052_policy_transfer as s
    from scripts.experimental import tt1065_rotary_transfer as arm
    prior = read(BASE.ROOT/'cases.json')
    assert all(digest(f)==h for f,h in prior['pins'].items())
    with np.load(BASE.DATA) as f:
        old = dict(f)
    motor,_ = s.models()
    _,_,optics,_ = s.F.E.bank()
    a,m,sim,stock = setup(t)
    assert a.model.geom('cl026_support').id in sim.second
    model = arm.Arm()
    with t.P.B.study():
        groups = list(t.D.load(m,0))
    with t.X.study():
        groups += list(t.D.load(m,0))
    groups += list(s.samples(m))
    records = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for i,((r,p,w,c,latch),row) in enumerate(zip(groups,prior['rows'],strict=True)):
            tick = w['ticks'][0]
            x = tick['x']
            np.testing.assert_array_equal(x,old['onset'][i])
            assert r['prefix']==row['prefix'] and row['violations']==[[],[]]
            if row['low']:
                continue
            q,eta = s.K.predict(x,optics)
            key = s.K.prior(x)[1]
            z = s.L.infer(s.W.key([tick],None,0),motor)[0]
            np.testing.assert_array_equal(z,old['z'][i,-1])
            center = reach.center(q,z)
            delta = directions(model.tangent(center))
            tapes = np.vstack([s.T.motion(tick['ref'],m.limits,q+h,eta,z) for h in delta])
            assert tapes.shape==(17,32,5) and abs(tapes).max()<=.8
            d = relocate(a,c)
            verify(a,stock,c,d)
            obs,twist = t.C.trial(a,sim,d,latch,tapes)
            y = obs['legal'].astype(bool)
            stress = np.zeros((len(y),2),bool)
            if y.any():
                for j,dz in enumerate((-.001,.001)):
                    shifted = t.A.shifted(a,d,dz)
                    stress[y,j] = s.D.score(a,sim,shifted,latch,tapes[y])['legal']
            assert y[0]==old['win'][i,1,-1]
            np.testing.assert_array_equal(stress[0],old['stress'][i,1,-1])
            records.append(dict(index=i,key=key,win=y,stress=stress,motion=twist,
                       approach=obs['approach'],delta=delta,center=center))
            if len(records)%10==0:
                print(len(records),round(process_time()-start,2),flush=True)
    data = ROOT/'trial.npz'
    np.savez_compressed(data,**{k:np.stack([d[k] for d in records]) for k in records[0]})
    files = [Path(__file__),PLAN,data,BASE.DATA,BASE.ROOT/'cases.json',arm.MODEL,
             Path(arm.__file__),Path(t.C.__file__),Path(s.T.__file__),Path(s.K.__file__),
             Path(reach.__file__),Path(s.L.__file__),s.L.DATA,reach.DATA]
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,cpu=process_time()-start),
                                               indent=2,allow_nan=False)+'\n')
    a.close()


if __name__=='__main__':
    run()
