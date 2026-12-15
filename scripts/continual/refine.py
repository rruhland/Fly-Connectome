"""CL120. Practice-only elite fitting with a matched fixed exploration control."""
from pathlib import Path
from time import process_time
import os
from unittest.mock import patch
import sys
import numpy as np
from . import contact_band as old
from .contact_band import policy,b,p,SHIFTS,_read,_write,digest

ROOT = Path('artifacts/cl120_refine')
PLAN = ROOT/'PROTOCOL.md'
SEED = 120052
SCALES = (1.,.75,.5,.35)
SIGMA = np.r_[.09,.08,.08,.10,.09,np.full(5,.008),1.5]


def rank(win,cost):
    mean = np.mean(cost,axis=1)
    return np.lexsort((np.arange(len(win)),mean,-win[:,0].astype(int),-win.sum(1)))


def practice(start,limits,seed,evaluate):
    lo = np.r_[limits[1,:5],np.full(5,-.069),3.]
    hi = np.r_[limits[2,:5],np.full(5,.069),32.]
    rng = np.random.default_rng(seed)
    centers = np.tile(start,(2,1))
    values,paid,scores,best = [],[],[],[]
    for scale in SCALES:
        jumps = rng.normal(size=(6,11))*SIGMA*scale
        noise = np.vstack([np.zeros(11),jumps,-jumps])
        moves = np.clip(centers[:,None]+noise,lo,hi)
        won,cost = evaluate(moves.reshape(-1,11))
        values.append(moves)
        paid.append(won.reshape(2,13,3))
        scores.append(cost.reshape(2,13,3))
        z,y,e = (np.concatenate(seq,axis=1) for seq in (values,paid,scores))
        leaders = np.stack([rank(w,c)[:3] for w,c in zip(y,e,strict=True)])
        best.append(leaders[:,0])
        centers[0] = np.average(z[0,leaders[0]],axis=0,weights=[3,2,1])
    return dict(z=z,paid=y,cost=e,best=np.stack(best,axis=1))


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long
    from scripts.experimental import tt1550_departure as grade
    begin = process_time()
    meta = old.ROOT/'checks.json'
    assert all(digest(k)==h for k,h in _read(meta)['pins'].items())
    files = {Path(o.__file__) for o in (old,b,b.stand,p,policy,policy.w.transfer.t,long,s.A,s.D,grade)}
    files.update([Path(__file__),PLAN,b.DATA,p.DATA,meta,old.DATA])
    with np.load(old.DATA) as f,np.load(p.DATA) as g:
        baseline,d = dict(f),dict(g)
    setup = s.L.setup
    with patch.object(s.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = b.stand.setup(s)
    rows = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for i,(key,pt,window,c,latch,_) in enumerate(b.records(m,long,files)):
            if not d['active'][i]:
                continue
            n, = np.where(baseline['index']==i)[0]
            if n%4!=slot:
                continue
            ref = window['ticks'][0]['ref']
            origin = d['values'][i,1]
            cache = {}
            def evaluate(z,indices=(4,0,8)):
                u = policy.motion(ref,m.limits,z)
                ids = [row.tobytes() for row in u]
                missing = {}
                for j,k in enumerate(ids):
                    if k not in cache:
                        missing[k] = j
                if missing:
                    assert tuple(indices)==(4,0,8)
                    subset = u[list(missing.values())]
                    ys,gs = [],[]
                    for h in indices:
                        cut = s.A.shifted(a,c,SHIFTS[h]) if h!=4 else c
                        out = s.D.score(a,sim,cut,latch,subset)
                        ys.append(out['legal'].astype(bool))
                        gs.append(np.nan_to_num(grade.cost(out),nan=100.,posinf=100.,neginf=100.))
                    for k,y,g in zip(missing,np.array(ys).T,np.array(gs).T,strict=True):
                        cache[k] = y,g
                return tuple(np.stack(v) for v in zip(*(cache[k] for k in ids),strict=True))
            data = practice(origin,m.limits,SEED+i,evaluate)
            np.testing.assert_array_equal(data['z'][0,0],origin)
            z = np.vstack([origin,data['z'][np.arange(2),data['best'][:,-1]]])
            test = np.zeros((3,9),bool)
            test[:,[4,0,8]] = evaluate(z)[0]
            u = policy.motion(ref,m.limits,z)
            for h in (1,2,3,5,6,7):
                cut = s.A.shifted(a,c,SHIFTS[h])
                test[:,h] = s.D.score(a,sim,cut,latch,u)['legal']
            np.testing.assert_array_equal(test[0],baseline['win'][n,:,2])
            rows.append(dict(index=i,panel=key[0],test=test,distinct=len(cache),**data))
            print(i,test.sum(1).tolist(),round(process_time()-begin,2),flush=True)
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-begin,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    import multiprocessing as mp
    from scripts.experimental import tt2310_rapid_practice,tt1432_long_cut
    assert len(os.listdir('/proc/self/task'))==1
    with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool:
        pool.starmap(run,enumerate(sorted(os.sched_getaffinity(0))[:4]),chunksize=1)
