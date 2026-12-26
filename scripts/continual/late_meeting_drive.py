"""CL1634 follow-up. Freeze the meeting estimate and vary terminal pan and wrist angles."""
from itertools import product
from pathlib import Path
from unittest.mock import patch
import gzip
import json
import os
import sys

import numpy as np

from . import late_meeting as model,late_meeting_native as study
from .late_meeting_capture import ROOT, cpu, digest, pins, history

LOCK = 'e3ac48a41aa91283cab926834a6bed0abac156dc1950f81cbc46eb7324fd4595'
ORIGINAL = '76da2bafd8d7b3fd8c8e0486e1947379dc82ba585cfb82eea06d802f1bf249c0'
GRID = np.array(list(product(range(-3,4),range(-2,3),range(-1,2))))
ZERO = len(GRID)//2


def movements(old, ref, code, limits, clock, mode):
    codes = np.tile(code,(len(GRID),1))
    codes[:,4] += GRID[:,0]*.15
    codes[:,5] += GRID[:,1]*.015*np.sign(code[0])
    codes[:,3] += GRID[:,2]*.16
    if mode=='late':
        return model.decode(codes,clock,old[:4],ref,limits)
    if mode!='immediate':
        raise ValueError(mode)
    k = np.arange(model.HORIZON+1)
    t = np.maximum(7.,clock+codes[:,10:11])
    step,lo,hi = limits[:,:5]
    v = codes[:,5:10]
    u = (codes[:,:5]-4.*v)/(t-4.5)
    blend = model.ramp(k-t+6.,4.)
    path = (ref+(model.ramp(k,1.)-blend)[:,:,None]*u[:,None]
            +(blend-model.ramp(k-t-1.,4.))[:,:,None]*v[:,None])
    return np.clip(np.diff(np.clip(path,lo,hi),axis=1)/step,-.8,.8)


def proof(job,env,cut,batch):
    with patch.object(job.fork,'H',model.HORIZON):
        out,u,q,n = job.fork.evaluate(*env,cut,
            [lambda j,q,ref,tape=tape:tape[j] for tape in batch])
    for a,b,k in zip(u,batch,n,strict=True):
        np.testing.assert_array_equal(a[:k],b[:k])
    return out,q,n


def finite(x):
    return [float(i) if np.isfinite(i) else None for i in x]


def choose(stable,wins):
    available = np.flatnonzero(stable if any(stable) else wins)
    if len(available):
        return int(min(available,key=lambda j:sum(GRID[j]**2)))
    return None


def run(job,t,env,cut,row,limits,mode):
    old = np.array(row['rates'][0])
    code = np.array(row['codes'][row['best']-1])
    f = np.array(row['f'])
    ref = np.array(row['ref'])
    batch = movements(old,ref,code,limits,60*f[2],mode)
    assert np.max(abs(batch))<=.8
    out,q,n = proof(job,env,cut,batch)
    wins = out['legal'].astype(bool)
    hit = out['approach'][:,18]==1
    if mode=='late':
        np.testing.assert_array_equal(batch[ZERO],row['rates'][row['best']])
        np.testing.assert_array_equal(q[ZERO,:n[ZERO]],row['q'][row['best']])
        assert (q[:,:5]==q[:1,:5]).all()
        assert wins[ZERO]==row['wins'][0][row['best']]
    ids = np.unique(np.r_[ZERO,np.flatnonzero(wins)])
    checks = []
    stable = wins.copy()
    for h,dz in enumerate(study.HEIGHTS[1:],1):
        shifted = t.A.shifted(env[2],cut,dz)
        result,_,_ = proof(job,env,shifted,batch[ids])
        win = result['legal'].astype(bool)
        if mode=='late':
            assert win[ids==ZERO].item()==row['wins'][h][row['best']]
        stable[ids] &= win
        checks.append(win.tolist())
    best = choose(stable,wins)
    cases = {}
    for i in {ZERO,best}-{None}:
        cases[str(i)] = dict(index=i,approach=finite(out['approach'][i]),exit=finite(out['exit'][i]),
            landing=finite(out['landing'][i]),q=q[i,:n[i]].tolist(),rates=batch[i].tolist(),steps=n[i])
    return dict(hit=hit.tolist(),wins=wins.tolist(),stable=stable.tolist(),indices=ids.tolist(),
                checks=checks,selected=best,cases=cases)


def main():
    output = ROOT/'drive.json.gz'
    if output.exists():
        raise FileExistsError(output)
    assert digest(ROOT/'DRIVE.md')==LOCK and digest(ROOT/'results.json')==ORIGINAL
    from . import braking_credit as job
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t

    archive = ROOT/'trials.json.gz'
    prior = history.load(archive)
    files = {Path(__file__),archive,ROOT/'DRIVE.md',ROOT/'results.json',*map(Path,prior['pins'])}
    with np.load(ROOT/'cuts.npz') as source:
        states = dict(source)
    core = min(os.sched_getaffinity(0))
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    env = (long,sim,arena)
    rows = [dict(id=r['id'],offset=r['offset']) for r in prior['rows']]
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for mode in ('late','immediate'):
                order = sorted(range(len(rows)),key=lambda i:not prior['rows'][i]['selected'])
                for i in order:
                    if cpu()>126:
                        break
                    cut = study.cuts(hand,long,states,i)
                    result = run(job,t,env,cut,prior['rows'][i],hand.limits[:,:5],mode)
                    rows[i][mode] = result
                    print(i,mode,sum(result['hit']),sum(result['wins']),sum(result['stable']),
                          result['selected'],round(cpu(),2),flush=True)
    finally:
        arena.close()
        stock.close()
    data = dict(rows=rows,pins=pins(files),grid=GRID.tolist(),cpu=cpu())
    raw = json.dumps(data,separators=(',',':'),allow_nan=False).encode()
    with output.open('xb') as stream:
        stream.write(gzip.compress(raw,mtime=0))
    print('complete',cpu(),flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
