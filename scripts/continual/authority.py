"""CL040. Compare the same nominal lift through two different joints."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import pitch
from .stand import setup, relocate, verify, read, digest

ROOT = Path('artifacts/cl040_authority')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'trial.npz'


def probes(delta):
    elbow = delta.copy()
    elbow[2] += elbow[1]
    elbow[1] = 0.
    return np.stack([np.zeros(5),delta,elbow])


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t, tt2052_policy_transfer as s
    from scripts.experimental import tt1065_rotary_transfer as arm
    assert all(digest(f)==h for f,h in read(pitch.ROOT/'cases.json')['pins'].items())
    with np.load(pitch.ROOT/'trial.npz') as f:
        old = dict(f)
    rows = read(pitch.BASE.ROOT/'cases.json')['rows']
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
        for j,i in enumerate(old['index']):
            r,p,w,c,latch = groups[i]
            assert r['prefix']==rows[i]['prefix']
            tick = w['ticks'][0]
            q,eta = s.K.predict(tick['x'],optics)
            z = s.L.infer(s.W.key([tick],None,0),motor)[0]
            center = pitch.reach.center(q,z)
            delta = probes(pitch.directions(model.tangent(center))[3])
            np.testing.assert_array_equal(delta[1],old['delta'][j,3])
            tapes = np.vstack([s.T.motion(tick['ref'],m.limits,q+h,eta,z) for h in delta])
            assert abs(tapes).max()<=.8
            d = relocate(a,c)
            verify(a,stock,c,d)
            trace = np.full((3,120,17),np.nan)
            native = sim.trajectories
            def traced(*args,**kwargs):
                return native(*args,traces=trace,**kwargs)
            with patch.object(sim,'trajectories',traced):
                obs = s.D.score(a,sim,d,latch,tapes)
            np.testing.assert_allclose(trace[:,0,6:11],np.tile(tick['q'][:5],(3,1)),atol=1.e-10)
            np.testing.assert_allclose(obs['approach'][:2],old['approach'][j,[0,3]],atol=1.e-9)
            y = obs['legal'].astype(bool)
            np.testing.assert_array_equal(y[:2],old['win'][j,[0,3]])
            stress = np.zeros((3,2),bool)
            stress[:2] = old['stress'][j,[0,3]]
            if y[2]:
                for h,dz in enumerate((-.001,.001)):
                    shifted = t.A.shifted(a,d,dz)
                    stress[2,h] = s.D.score(a,sim,shifted,latch,tapes[2:])['legal'][0]
            records.append(dict(index=i,eta=eta,win=y,stress=stress,delta=delta,
                                q0=tick['q'][:5],ref0=tick['ref'][:5],commands=tapes,
                                limits=m.limits[:,:5],
                                approach=obs['approach'],encoder=trace[:,1:33,6:11],
                                reference=trace[:,:32,11:16]))
    np.savez_compressed(DATA,**{k:np.stack([d[k] for d in records]) for k in records[0]})
    files = [Path(__file__),PLAN,DATA,pitch.ROOT/'trial.npz',pitch.ROOT/'cases.json',
             arm.MODEL,Path(arm.__file__),Path(s.D.__file__),Path(s.T.__file__)]
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,cpu=process_time()-start),
                                               indent=2,allow_nan=False)+'\n')
    a.close()


if __name__=='__main__':
    run()
