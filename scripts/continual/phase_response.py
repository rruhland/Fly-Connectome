"""CL113. Matched six-tick interventions with fixed incoming motion."""
from itertools import product
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import payload as old,motion_memory_score as prior
from .motion_memory_score import H,_read,_write,digest,references

ROOT = Path('artifacts/cl113_phase_response')
PLAN = ROOT/'PROTOCOL.md'
SIGNS = np.array([(0,)*5]+[s for s in product((-1,1),repeat=5) if np.prod(s)==1])


def alternatives(ref,u,start,limits):
    stride,lo,hi = limits[:,:5]
    goals = references(ref,u,limits)
    steps = np.tile(u,(len(SIGNS),1,1))
    now = np.broadcast_to(goals[start],(len(SIGNS),5)).copy()
    assert 1<=start<len(u)
    for k in range(start,len(u)):
        target = goals[np.minimum(k+1+SIGNS,len(u)),np.arange(5)]
        steps[:,k] = np.clip((target-now)/stride,-.8,.8)
        now += steps[:,k]*stride
        assert (now>=lo-1.e-9).all() and (now<=hi+1.e-9).all()
    np.testing.assert_allclose(steps[0],u,atol=1.e-10,rtol=0.)
    steps[0] = u
    return steps


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt2052_policy_transfer as s
    start = process_time()
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = old.stand.setup(t)
    rows = _read(old.base.ROOT/'cases.json')['rows']
    source,_ = prior.payload.load('original')
    groups = old.groups(t,s,m)
    files = {Path(__file__),PLAN,old.ROOT/'original.json',old.base.ROOT/'cases.json'}
    files.update(Path(mod.__file__) for mod in (t,s,t.C,t.D,old,old.stand,prior,prior.job,prior.payload))
    records = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for i in range(slot,61,4):
            r,p,w,c,latch = groups[i]
            assert r['prefix']==rows[i]['prefix']
            cut = old.stand.relocate(a,c)
            old.stand.verify(a,stock,c,cut)
            end = prior.endpoint(source['eta'][i])
            tapes = alternatives(source['ref'][i],source['tape'][i],end-H,m.limits)
            result = old.evaluate(t,s,a,sim,cut,latch,tapes)
            for k in ('win','stress'):
                np.testing.assert_array_equal(result[k][0],source[k][i,1])
            assert bool(result['approach'][0,18]==1)==bool(source['approach'][i,1,18]==1)
            states = result['encoder']
            np.testing.assert_allclose(states[0],source['encoder'][i,1],atol=1.e-9,rtol=0.)
            prefix = states[:,:end-H]
            np.testing.assert_array_equal(prefix,np.broadcast_to(prefix[0],prefix.shape))
            records.append(dict(index=i,end=end,tapes=tapes,**result))
            print(i,int(result['win'].sum()),flush=True)
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,limits=m.limits,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    import multiprocessing as mp
    from scripts.experimental import tt2310_rapid_practice,tt2052_policy_transfer
    assert len(os.listdir('/proc/self/task'))==1
    with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool:
        pool.starmap(run,enumerate(sorted(os.sched_getaffinity(0))[:4]),chunksize=1)
