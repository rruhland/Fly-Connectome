"""Verify single-stroke inference against the CL216 and CL217 batched readings."""
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
from . import motion_carry as test
from .motion_carry import first, practice, source, motor, ROOT, _read, _write, digest


def infer(model,q,r,u,limits):
    # Vectorize hypotheses, never combine separate observations.
    grid = first.grid.GRID
    assert q.shape==(motor.OBSERVE+1,5) and r.shape==(5,) and u.shape==(motor.OBSERVE,5)
    home = first.learner.link.HOME
    state = np.repeat(q[None],len(grid),axis=0)
    state[:,:,4] = home+grid[:,None]*(q[:,4]-home)
    stride,lo,hi = limits[:,:5]
    path = np.empty_like(state)
    path[:,0] = r
    path[:,0,4] = home+grid*(r[4]-home)
    for j,command in enumerate(u):
        r = np.clip(r+stride*command,lo,hi)
        target = np.repeat(r[None],len(grid),axis=0)
        target[:,4] = np.clip(home+grid*(r[4]-home),lo[4],hi[4])
        path[:,j+1] = path[:,j]+np.clip(target-path[:,j],-.8*stride,.8*stride)
    motion = [x.reshape(-1,5) for x in (state[:,:-2],state[:,1:-1],path[:,:-2],path[:,1:-1],path[:,2:])]
    pred = model.step(*motion)[:,4].reshape(len(grid),-1)
    observed = home+(pred-home)/grid[:,None]
    err = abs(observed-q[2:,4]).mean(1)
    prob = np.exp(np.maximum(-6.,(err.min()-err)/.002))
    return prob@grid/prob.sum()


def run():
    start = process_time()
    a,_,_,ids,_,files = source.load()
    _,_,q,_,r,_,_,_ = practice.prior.samples()
    model = practice.practice(q,r,np.arange(len(q))%9,ids)
    with np.load(source.ROOT/'trials-0.npz') as z:
        limits = z['limits']
    n = motor.OBSERVE
    roots = (first.ROOT,ROOT)
    files.update([Path(__file__),Path(test.__file__),Path(first.grid.__file__),Path(first.__file__)])
    for root in roots:
        meta = root/'results.json'
        files.add(meta)
        assert all(digest(p)==v for p,v in _read(meta)['pins'].items())
    ref = first.grid.estimate(model,a['q'][:,:,:3,:n+1].reshape(-1,n+1,5),
            np.repeat(a['ref'][:,:,None],3,axis=2).reshape(-1,5),
            a['public'][:,:,:3,:n].reshape(-1,n,5),limits).reshape(-1,3,3)
    vals = []
    for i,g,h in np.ndindex(ref.shape):
        args = model,a['q'][i,g,h,:n+1],a['ref'][i,g],a['public'][i,g,h,:n],limits
        before = perf_counter()
        est = infer(*args)
        vals.append(1000*(perf_counter()-before))
        np.testing.assert_allclose(est,ref[i,g,h],rtol=0.,atol=1e-10)
    record = dict(n=len(vals),milliseconds=np.percentile(vals,[50,95,99,100]).tolist(),
                  cpu=process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    _write(ROOT/'timing.json',record)
    print(len(vals),record['milliseconds'])


if __name__=='__main__':
    run()
