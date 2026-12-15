"""CL209. Matched interventions in hidden roll-scale conditions on two other panels."""
from pathlib import Path
import sys
import os
from time import process_time
from unittest.mock import patch
import multiprocessing as mp
import numpy as np
from . import wrist_scale_trials as pilot
from .wrist_scale_trials import prior,data,link,digest,_read,_write

ROOT = Path('artifacts/cl209_scale_memory')
STEP = 2*np.pi/4096


def capture(t,s,a,sim,c,latch,u,initial):
    physical = u.reshape(-1,32,5)
    traces = np.full((len(physical),120,17),np.nan)
    native = sim.trajectories
    def traced(*args,**kwargs):
        return native(*args,traces=traces,**kwargs)
    with patch.object(sim,'trajectories',traced):
        out = t.D.score(a,sim,c,latch,physical)
    hit = out['approach'][:,18]==1
    assert np.all(60*out['approach'][hit,0]-.125>=8)
    y = np.zeros((len(physical),3),bool)
    y[:,0] = out['legal']
    for j,dz in enumerate((-.001,.001),1):
        if y[:,0].any():
            cut = t.A.shifted(a,c,dz)
            y[y[:,0],j] = t.D.score(a,sim,cut,latch,physical[y[:,0]])['legal']
    q = traces[:,:9,6:11].copy()
    assert np.isfinite(q).all()
    np.testing.assert_allclose(q[:,0],np.tile(initial[:5],(len(q),1)),atol=1.e-10)
    q = q.reshape(*u.shape[:2],9,5)
    for k,gain in enumerate(link.GAINS):
        q[k,:,:,4] = link.convert(q[k,:,:,4],1./gain)
    q = STEP*np.rint(q/STEP)
    return y.reshape(*u.shape[:2],3),q


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt2052_policy_transfer as s
    start = process_time()
    meta = prior.base.ROOT/'cases.json'
    rows = _read(meta)['rows']
    original,_ = data.load('original')
    files = {Path(__file__),ROOT/'PROTOCOL.md',meta,prior.ROOT/'original.json',prior.ROOT/'original.npz',
             s.L.DATA,s.W.M.PLAN,pilot.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (link,data,prior,prior.stand,t,t.D,t.A,s,s.L,s.W,s.W.M,s.T,s.K,s.F.E,pilot))
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = prior.stand.setup(t)
    _,_,optics,_ = s.F.E.bank()
    policy = (s,s.models()[0],optics)
    records = []
    groups = prior.groups(t,s,m)
    with t.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for i in range(slot,len(groups),4):
            if 61<=i<148:
                continue
            r,p,w,c,latch = groups[i]
            assert r['prefix']==rows[i]['prefix']
            tick = w['ticks'][0]
            public,physical,obs = pilot.plan(tick,m.limits,policy,link.ACTIONS)
            np.testing.assert_array_equal(physical[0,0],original['tape'][i])
            cut = prior.stand.relocate(a,c)
            y,q = capture(t,s,a,sim,cut,latch,physical,tick['q'])
            np.testing.assert_array_equal(y[0,0],np.r_[original['win'][i,1],original['stress'][i,1]])
            ref = np.stack([link.sense(tick,g)['ref'][:5] for g in link.GAINS])
            np.testing.assert_allclose(ref[:,4],obs[:,1])
            records.append(dict(index=i,launch=rows[i]['launch'],ref=ref,
                                public=public[:,:,:8],outcome=y,q=q))
    dest = ROOT/f'trials-{slot}.npz'
    np.savez_compressed(dest,limits=m.limits,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    a.close()
    stock.close()
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(slot,len(records),process_time()-start,flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice,tt2052_policy_transfer
    assert len(os.listdir('/proc/self/task'))==1
    cores = sorted(os.sched_getaffinity(0))[:4]
    todo = [(j,cores[j%len(cores)]) for j in range(4) if not (ROOT/f'trials-{j}.json').exists()]
    with mp.get_context('fork').Pool(len(cores),maxtasksperchild=1) as pool:
        pool.starmap(run,todo,chunksize=1)
