"""CL022. Record first-step readings and legal rewards in a matched lag experiment."""
import json
from itertools import chain, product
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from .early_recovery import digest
from .response_screen import read

ROOT = Path('artifacts/cl022_latency_memory')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'receipts.npz'


def schedules(pair, ref, limits):
    """Initial movement i, then movement j. Both use the original reference clock."""
    stride, lo, hi = limits[:,:5]
    def combine(i,j):
        if i == j:
            return pair[i].copy()
        target, actual = ref[:5].copy(), ref[:5].copy()
        out = []
        for t, cmd in enumerate(pair[j]):
            target = np.clip(target+cmd*stride,lo,hi)
            issued = pair[i,0] if t==0 else np.clip((target-actual)/stride,-.8,.8)
            actual = np.clip(actual+issued*stride,lo,hi)
            out.append(issued)
        return np.array(out)
    u = np.stack([combine(i,j) for i,j in product(range(2),repeat=2)])
    assert abs(u).max()<=.8
    return u


def lagged(u):
    return np.pad(u[:,:-1],((0,0),(1,0),(0,0)))


def collect():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2052_policy_transfer as s
    model,_ = s.models()
    _,_,optics,_ = s.F.E.bank()
    assert digest(s.DATA)==read(s.ROOT/'summary.json')['data']
    with np.load(s.DATA) as d:
        held = d['legal']
    rows,x,_,n = s.G.load()
    # TT2050 includes 71 extra selector examples outside TT2051 motor training.
    assert n==204 and len(rows)==n+142
    rows, x, n = rows[:133]+rows[n:],np.vstack([x[:133],x[n:]]),133
    a,motor,sim = s.L.setup(0)
    early = (item for group in s.W.GROUPS[:3] for item in group.load(motor,0))
    cases, runs = [], []
    with s.L.P.T.course(a),s.L.P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,pt,w,c,latch) in enumerate(chain(early,s.samples(motor))):
            assert rows[i]['prefix']==r['prefix']
            tick = w['ticks'][0]
            key = s.W.key([tick],None,0)
            np.testing.assert_array_equal(key,x[i])
            q, eta = s.K.predict(tick['x'],optics)
            z = s.L.infer(key,model)[0]
            pair = np.concatenate([s.T.motion(tick['ref'],motor.limits,q,eta-j,z) for j in range(2)])
            u = schedules(pair,np.array(tick['ref']),np.asarray(motor.limits))
            tests = np.concatenate([u,lagged(u)])
            trace = np.full((len(tests),120,17),np.nan)
            native = sim.trajectories
            def traced(*args,**kwargs):
                return native(*args,traces=trace,**kwargs)
            with patch.object(sim,'trajectories',traced):
                out = s.D.score(a,sim,c,latch,tests)
            legal = out['legal'].astype(bool)
            if i<n:
                assert legal[0]==bool(model['final'][i,0,0])
            else:
                np.testing.assert_array_equal(legal[[0,3]],held[i-n,[3,4]])
            np.testing.assert_allclose(out['rates'][:,:2],tests[:,:2],atol=1e-10)
            np.testing.assert_allclose(trace[:,0,6:11],np.tile(tick['q'][:5],(8,1)),atol=1e-10)
            encoder = trace[:,1,6:11]
            assert np.isfinite(encoder).all()
            np.testing.assert_array_equal(encoder,encoder[[0,0,2,2,4,4,4,4]])
            cases.append(dict(prefix=r['prefix'],launch=r['launch'],leg=r['leg'],
                              fast=tick['x'][4]<=-4))
            runs.append(dict(q=tick['q'][:5],prev=w['pre'][-1]['q'][:5],ref=tick['ref'][:5],
                             command=pair[:,0],encoder=encoder[[0,2,4]],paid=legal.reshape(2,2,2)))
            if i%40==0:
                print(i,round(process_time()-start,1),flush=True)
    assert len(cases)==275
    np.savez_compressed(DATA,**{k:np.stack([row[k] for row in runs]) for k in runs[0]})
    files = [PLAN,DATA,s.DATA,s.L.DATA,s.PLAN,Path(__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,rows=cases,cpu=process_time()-start),
                                               indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    collect()
