"""CL030. Pitch-preserving shoulder, elbow and wrist displacement on the stand."""
import sys
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import contact_phase as phase
from .stand import setup, relocate, verify, digest, read

ROOT = Path('artifacts/cl030_reach')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'reach.npz'


def center(q,z):
    side = 1 if q[0]>0 else -1
    return q+z[:5]*[side*.095,.055,.055,.125,side*.16]+[0.,.065,.065,0.,0.]


def step(tangent):
    v = tangent[2,1:4]
    projected = v-v.mean()
    delta = .06*projected/max(1e-12,projected@projected)
    return np.r_[0.,delta*.32/max(.32,abs(delta).max()),0.]


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t, tt2052_policy_transfer as s
    from scripts.experimental import tt1065_rotary_transfer as arm
    prior = read(phase.base.ROOT/'cases.json')
    assert all(digest(f)==h for f,h in read(phase.ROOT/'cases.json')['pins'].items())
    with np.load(phase.base.DATA) as f,np.load(phase.DATA) as p:
        old = dict(f)
        times = p['times'][:,1,::2]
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
            np.testing.assert_array_equal(tick['x'],old['onset'][i])
            assert r['prefix']==row['prefix'] and row['violations']==[[],[]]
            q,eta = s.K.predict(tick['x'],optics)
            np.testing.assert_allclose(times[i],phase.clocks(eta,tick['x'][4])[1,::2])
            z = old['z'][i,-1]
            nominal = center(q,z)
            adjust = step(model.tangent(nominal))
            assert np.sign((q+adjust)[0])==np.sign(q[0])
            pred = np.diff(model.pose(np.stack([nominal,nominal+adjust])),axis=0)[0]
            tapes = np.vstack([s.T.motion(tick['ref'],m.limits,q+adjust,v,z) for v in times[i]])
            assert abs(tapes).max()<=.8
            d = relocate(a,c)
            verify(a,stock,c,d)
            obs,twist = t.C.trial(a,sim,d,latch,tapes)
            y = obs['legal'].astype(bool)
            stress = np.zeros((2,2),bool)
            if y.any():
                for j,dz in enumerate((-.001,.001)):
                    shifted = t.A.shifted(a,d,dz)
                    stress[y,j] = s.D.score(a,sim,shifted,latch,tapes[y])['legal']
            records.append(dict(win=y,stress=stress,motion=twist,approach=obs['approach'],
                                departure=obs['exit'],times=times[i],adjust=adjust,pred=pred))
    np.savez_compressed(DATA,**{k:np.stack([d[k] for d in records]) for k in records[0]})
    files = [Path(__file__),PLAN,DATA,phase.DATA,phase.base.DATA,phase.base.ROOT/'cases.json',
             arm.MODEL,Path(arm.__file__),Path(t.C.__file__),Path(s.T.__file__)]
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,cpu=process_time()-start),
                                               indent=2,allow_nan=False)+'\n')
    a.close()


if __name__=='__main__':
    run()
