"""Reissue the five selected TT1550 movements and export only public training pairs."""
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1550_departure as B
from .tt4_transfer_trial import _hash, _read, _write

P,D = B.P,B.D
DATA = B.ROOT/'demonstrations.npz'


def run():
    start = process_time()
    source = B.ROOT/'summary.json'
    s = _read(source)
    assert all(_hash(Path(f))==h for f,h in s['pins'].items())
    with np.load(B.DATA) as f:
        bank = dict(f)
    P.S.C.worker([1])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    trace = np.empty((1,120,17))
    raw = sim.trajectories

    def record(*args,**kwargs):
        trace.fill(np.nan)
        return raw(*args,traces=trace,**kwargs)

    pairs,rows = [],[]
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]),patch.object(sim,'trajectories',record):
        cases = {r['prefix']:(w,c,latch) for r,pt,w,c,latch in B.cases(m)}
        for i,r in enumerate(s['rows']):
            if not r['legal'] or r['offset']:
                continue
            w,c,latch = cases[r['prefix']]
            t = w['ticks'][0]
            u = B.motion(t['x'],t['ref'],m.limits,bank['coef'],bank['chosen'][i])
            np.testing.assert_array_equal(u[0],bank['drives'][i,1])
            out = D.score(a,sim,c,latch,u)
            assert out['legal'][0]
            np.testing.assert_allclose(out['exit'][0,2:5],r['exit'],rtol=0,atol=1.e-8)
            ref = np.asarray(t['ref'][:5])
            q = trace[0,:32,6:11]
            np.testing.assert_array_equal(q[0],t['q'][:5])
            n = int(np.isfinite(q[:,0]).sum())
            error = float(np.max(abs(u[0,:n]-out['rates'][0,:n])))
            assert error < 1.e-9
            rows.append(dict(prefix=r['prefix'],n=n,error=error))
            for j in range(n):
                pairs.append(dict(x=t['x'],q0=t['q'][:5],ref0=t['ref'][:5],
                                  tick=j,q=q[j].copy(),ref=ref,u=u[0,j]))
                ref = np.clip(ref+m.limits[0,:5]*u[0,j],*m.limits[1:,:5])
    np.savez_compressed(DATA,**{k:np.array([p[k] for p in pairs]) for k in pairs[0]})
    result = dict(rows=rows,n=len(pairs),cpu=process_time()-start,source=_hash(source),
                  data=_hash(DATA),runner=_hash(Path(__file__)))
    _write(B.ROOT/'reissue.json',result)
    print(result)


if __name__=='__main__':
    run()
