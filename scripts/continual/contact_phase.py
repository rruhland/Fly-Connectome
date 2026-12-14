"""CL029. Exchange some or all of expected contact delay across two fixtures."""
from pathlib import Path
from time import process_time
import sys
import json

import numpy as np
from . import body_transfer as base
from .stand import read, digest, DELTA, setup, relocate, verify

ROOT = Path('artifacts/cl029_contact_phase')
DATA = ROOT/'contact.npz'
PLAN = ROOT/'PROTOCOL.md'


def clocks(eta,vy):
    ticks = abs(DELTA[1])*60/max(2.,-.88*vy)
    return eta+ticks*np.array([[0.,-.5,-1.],[0.,.5,1.]])


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t, tt2052_policy_transfer as s
    prior = read(base.ROOT/'cases.json')
    assert all(digest(f)==h for f,h in prior['pins'].items())
    with np.load(base.DATA) as f:
        old = dict(f)
    _,_,optics,_ = s.F.E.bank()
    a,m,sim,stock = setup(t)
    original = s.L.P.cache._env(stock).engine.predict
    assert a.model.geom('cl026_support').id in sim.second
    with t.P.B.study():
        groups = list(t.D.load(m,0))
    with t.X.study():
        groups += list(t.D.load(m,0))
    groups += list(s.samples(m))
    records = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]):
        for i,((r,p,w,c,latch),row) in enumerate(zip(groups,prior['rows'],strict=True)):
            tick = w['ticks'][0]
            np.testing.assert_array_equal(tick['x'],old['onset'][i])
            assert r['prefix']==row['prefix'] and row['violations']==[[],[]]
            q,eta = s.K.predict(tick['x'],optics)
            times = clocks(eta,tick['x'][4])
            z = old['z'][i,-1]
            d = relocate(a,c)
            verify(a,stock,c,d)
            outputs = []
            for b,(arena,engine,cut) in enumerate(((stock,original,c),(a,sim,d))):
                tapes = np.vstack([s.T.motion(tick['ref'],m.limits,q,v,z) for v in times[b]])
                assert abs(tapes).max()<=.8
                with s.L.P.T.course(arena):
                    obs,twist = t.C.trial(arena,engine,cut,latch,tapes)
                    y = obs['legal'].astype(bool)
                    stress = np.zeros((3,2),bool)
                    if y.any():
                        for j,dz in enumerate((-.001,.001)):
                            shifted = t.A.shifted(arena,cut,dz)
                            stress[y,j] = s.D.score(arena,engine,shifted,latch,tapes[y])['legal']
                assert y[0]==old['win'][i,b,-1]
                np.testing.assert_array_equal(stress[0],old['stress'][i,b,-1])
                outputs.append(dict(win=y,stress=stress,motion=twist,approach=obs['approach'],
                                    departure=obs['exit'],times=times[b]))
            records.append({k:np.stack([v[k] for v in outputs]) for k in outputs[0]})
            if i%40==0:
                print(i,round(process_time()-start,2),flush=True)
    np.savez_compressed(DATA,**{k:np.stack([d[k] for d in records]) for k in records[0]})
    files = [Path(__file__),PLAN,DATA,base.DATA,base.ROOT/'cases.json',Path(t.C.__file__),Path(s.T.__file__)]
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,cpu=process_time()-start),
                                               indent=2,allow_nan=False)+'\n')
    a.close()


if __name__=='__main__':
    run()
