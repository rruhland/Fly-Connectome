"""CL023. New latency comparisons under matched TT2051 commitments."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import latency_memory as s
from .early_recovery import digest
from .response_screen import read

ROOT = Path('artifacts/cl023_latency_transfer')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'receipts.npz'


def capture():
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2310_rapid_practice as t, tt2311_rapid_transfer as audit
    old = audit.check('carry')
    a,m,sim = t.L.setup(0)
    with t.P.B.study():
        groups = list(t.D.load(m,0))
    with t.X.study():
        groups += list(t.D.load(m,0))
    with np.load(t.P.F.BANK) as f:
        bank = dict(f)
    model = {k:bank['motor_'+k] for k in ('base','x','coef')}
    runs,rows = [],[]
    low = 0
    with t.L.P.T.course(a),t.L.P.S.C.NEAR.local.partner.enabled([]):
        for r,p,w,cut,latch in groups:
            tick = w['ticks'][0]
            pose,eta = t.P.K.predict(tick['x'],bank)
            key = t.W.M.key(tick,bank['center'])
            z = t.L.infer(key,model)[0]
            pair = np.concatenate([t.P.T.motion(tick['ref'],m.limits,pose,eta-j,z) for j in range(2)])
            u = s.c.schedules(pair,np.array(tick['ref']),np.asarray(m.limits))[:2]
            tests = np.concatenate([u,s.c.lagged(u)])
            trace = np.full((4,120,17),np.nan)
            native = sim.trajectories
            def traced(*args,**kwargs):
                return native(*args,traces=trace,**kwargs)
            with patch.object(sim,'trajectories',traced):
                out = t.D.score(a,sim,cut,latch,tests)
            y = out['legal'].astype(bool)
            if t.W.V.flight(tick['x'])[1]<=t.P.LIMIT:
                assert old['prefix'][low]==r['prefix'] and y[0]==old['legal'][low,0]
                low += 1
            np.testing.assert_allclose(out['rates'][:,:2],tests[:,:2],atol=1e-10)
            np.testing.assert_allclose(trace[:,0,6:11],np.tile(tick['q'][:5],(4,1)),atol=1e-10)
            encoder = trace[:,1,6:11]
            assert np.isfinite(encoder).all()
            np.testing.assert_array_equal(encoder,encoder[[0,0,2,2]])
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],leg=r['leg'],panel=r['panel'],
                             fast=tick['x'][4]<=-4))
            runs.append(dict(q=tick['q'][:5],prev=w['pre'][-1]['q'][:5],ref=tick['ref'][:5],
                             command=u[0,0],encoder=encoder[[0,2]],paid=y.reshape(2,2)))
    assert low==34 and len(rows)==61
    np.testing.assert_allclose(np.asarray(m.limits)[0,:5],5.2/60)
    np.savez_compressed(DATA,**{k:np.stack([row[k] for row in runs]) for k in runs[0]})
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f)
            for f in (Path(__file__),DATA,PLAN,s.c.DATA,t.P.F.BANK,t.ROOT/'carry.npz')}
    (ROOT/'cases.json').write_text(json.dumps(dict(rows=rows,pins=pins,cpu=process_time()-start),
                                               indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    capture()
