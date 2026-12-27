"""CL1782. Fit a common shift in effort with a separate visually revised component."""
import json
from pathlib import Path
import sys

import numpy as np

from . import rise_reserve as first
from .rise_reserve import cpu, study, src, common, pair, fit

ROOT = Path('artifacts/cl1782_effort_shift')
MODES = ('both','weak')
SHAPE = (5,4)


def basis(e):
    frames = e['frames']
    if not frames:
        return np.empty((0,5))
    h = frames[0]['choice']['originalH']-np.arange(len(frames))
    v = np.exp(-.5*((h[:,None]-[6.,3.,0.,-3.,-6.])/1.58)**2)
    return v/np.maximum(1.,v.sum(1,keepdims=True))


def signal(e):
    # Ratio .55 is the initial default, no magnitude before optical revision.
    r = np.array([t['choice']['ratio'] for t in e['frames']])
    return np.clip((r-.65)/.13,0.,1.)


def apply(x,b,mark,w):
    y = b@w
    a = np.repeat(x[None],len(w),axis=0)
    a[:,:,2::11] += y[:,:,:1]+y[:,:,1:2]*mark[None,:,None]
    a[:,:,3::11] += y[:,:,2:3]
    a[:,:,5::11] += y[:,:,3:]
    return a


def choose(state):
    return first.key(state)>.20


def samples(files,mode):
    data = []
    for e,state,tape,panel in study.films(files):
        if panel==1750:
            break
        p, = e['p']
        if not choose(state) or not e['frames'] or mode=='weak' and p[109]>.7:
            continue
        data.append((e,state,tape,fit.baseline(e),basis(e),signal(e)))
    return data


def value(data,w,sim,play):
    records = []
    changes = []
    for e,state,tape,x,b,mark in data:
        p, = e['p']
        u,q = play(p,e,apply(x,b,mark,w),np.repeat(state[None],len(w),axis=0))
        np.testing.assert_array_equal(u[0],tape)
        common.validate(e,u)
        h = np.stack([sim(fit.timing.desynchronize(p,j),u,e['setup']) for j in study.PHASES])
        low,n = study.height(h,e['deadline'])
        second = low[:,:,1]
        value = .52*n+.28*(low>=50).sum(-1)+.55*(n>=2)+.37*(second>=45)+.79*(n>0)
        value += 1.25*np.minimum(second/52.,1.)+.55*np.minimum(low[:,:,0]/58,1.)
        y = .35*value[0]+.22*value.mean(0)+.43*value.min(0)
        d = y-y[0]
        cost,t,i,tail = common.base.motion.motion(e,q,u)
        d = d+.45*np.minimum(d,0.)-.17*(cost-cost[0])-.095*(i-i[0]+t-t[0])
        records.append([n[0],n[0]>0,n[0]>=2,t,i])
        changes.append(d*(2. if p[109]<.7 else 1.))
    return np.mean(changes,0)-.00012*(w*w).mean((1,2)),np.sum(records,axis=0)


def inputs():
    return [*first.inputs(),Path(__file__),ROOT/'PROTOCOL.md']


def train(mode):
    assert mode in MODES
    files = inputs()
    sample = samples(files,mode)
    rng = np.random.default_rng(178200)
    mean = best = np.zeros(SHAPE)
    sigma = np.broadcast_to([5.8,3.6,1.65,1.25],SHAPE)
    log = []
    with pair.runtime() as (play,sim):
        for i in range(30):
            noise = rng.normal(size=(32,*SHAPE))
            noise[-10:] *= .28
            batch = np.concatenate(([np.zeros(SHAPE),best,mean],mean+sigma*noise,mean-sigma*noise)).clip(-15,15)
            scores,n = value(sample,batch,sim,play)
            order = np.argsort(-scores,kind='stable')
            best = batch[order[0]]
            elite = batch[order[:8]]
            mean = .30*mean+.70*elite.mean(0)
            sigma = np.maximum(.16,.65*sigma+.35*elite.std(0))
            log.append(dict(step=i,score=float(scores.max()),hits=n[:,order[0]].tolist(),
                            prior=n[:,0].tolist(),cpu=cpu()))
            print(mode,log[-1],flush=True)
    with (ROOT/f'{mode}.json').open('x') as f:
        json.dump(dict(mode=mode,w=best.tolist(),log=log,pins=src.pins(files),cpu=cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    train(sys.argv[1])
