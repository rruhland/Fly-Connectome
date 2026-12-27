"""CL1689. Late correction in a compact basis with paired advantage training."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import branch_rates as fit, branch_rates_screen as comparison
from .branch_rates import prior,train,src,run,ref,timing,motor,screen
from .branch_rates_screen import film

ROOT = Path('artifacts/cl1689_late_credit')
CENTERS = [-4.,-7.,-10.,-13.,-16.,-19.,-22.]
DIM = len(CENTERS)
KINDS = ('normal','mild')
N,STEPS = 96,14


def basis(e):
    w = np.zeros((len(e['frames']),DIM))
    if len(w) and e['cut']<e['stop'] and e['ratio']>.71:
        h = np.array([f['choice']['originalH'] for f in e['frames']])
        ok = (np.arange(len(w))>=e['cut']-e['r']['start'])&(h< -3.)
        w[ok] = prior.basis(h[ok],CENTERS)
    return w


def practice(play,files,kind):
    assert kind in KINDS
    for e,p,x,_,m in fit.training(play,'delay',files):
        z = basis(e)
        if np.any(z):
            p = p.copy()
            if kind=='mild':
                p[118:120] *= .25
                p[138:141] *= .25
            yield e,p,x,z,m


def score(e,y):
    n = run.fit.prev.count(y,e['deadline'])
    h = run.fit.prev.count(y,e['deadline'],50)
    # Include the first unrealized continuation for partial credit.
    slot = np.minimum(1+n,y.shape[1]-1)
    v,r,d,t = y[np.arange(len(n)),slot,:4].T
    valid = (t>0)&(t<e['deadline'])
    margin = np.minimum((v-.05)/.14,(r-.045)/.035)
    near = np.clip(1-d/.076,-1,1)
    progress = np.where(valid,np.clip(margin,-1,1)+.4*near,
                        np.where(d>0,-1.+.4*near,-1.4))
    return (3*n+1.5*h-3*np.maximum(n[0]-n,0)+.65*progress)


def reward(play,sim,batch,w):
    values = []
    for e,p,x,z,state in batch:
        u,q = play(p,e,fit.rates(x,z,w),np.repeat(state,len(w),axis=0))
        motor.check_commands(e,u)
        prefix = e['r']['start']+np.argmax(z.any(1))
        assert np.all(u[:,:prefix]==u[0,:prefix])
        a = []
        for t in (-6,0,6):
            y = sim(timing.desynchronize(p,t),u,e['setup'])
            a.append(score(e,y))
        v = np.array(a)-1.35*fit.motion(e,q)
        values.append(v-v[:,:1])
    a = np.array(values).reshape(-1,6,len(w))
    return (.65*a.mean(1)+.35*a.min(1)).mean(0)-.001*np.mean(w*w,axis=(1,2))


def learn(kind):
    files = [ROOT/'PROTOCOL.md',Path(__file__),fit.FIT,run.BASE,Path(fit.__file__),
             Path(fit.films.old.__file__),Path(train.alt.__file__),Path(prior.__file__),
             Path(timing.__file__),Path(motor.__file__),*run.sources()]
    rng = np.random.default_rng(168900)
    base = mean = best = np.zeros((DIM,3))
    spread = np.full_like(base,4.)
    trace = []
    with fit.runtime() as (play,sim):
        batch = list(practice(play,files,kind))
        for j in range(STEPS):
            common = rng.normal(size=(N//2,DIM,1))
            local = rng.normal(size=(N//2,DIM,3))
            noise = spread*(.9*common+.44*local)
            population = np.concatenate(([base,best,mean],mean+noise,mean-noise)).clip(-16,16)
            value = reward(play,sim,batch,population)
            elite = np.argsort(-value,kind='stable')[:12]
            assert value[0]==0 and np.isfinite(value).all()
            best = population[elite[0]]
            trace.append(dict(value=float(value.max()),w=best.tolist(),mean=float(value[2])))
            mean = .25*mean+.75*population[elite].mean(0)
            spread = np.maximum(.23,.4*spread+.6*population[elite].std(0))
            print(kind,len(batch),j,value.max(),ref.job.cpu(),flush=True)
    out = dict(trace=trace,mode=kind,n=len(batch),weights=best.tolist(),pins=src.pins(files),
               cpu=ref.job.cpu())
    with (ROOT/f'{kind}.json').open('x') as f:
        json.dump(out,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    learn(sys.argv[1])
