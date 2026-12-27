"""CL1781. Optimize repeated flight, conditioned on pre-drop and online arm response."""
import json
from pathlib import Path
import sys

import numpy as np

from . import flight_floor as study
from .flight_floor import common, cpu, pair, fit, src

ROOT = Path('artifacts/cl1781_rise_reserve')
MODES = ('weak','both')
KNOTS = np.array([7.,4.,1.,-2.,-5.,-8.])
SHAPE = (6,5)


def basis(e):
    frames = e['frames']
    if not frames:
        return np.empty((0,len(KNOTS)))
    h = frames[0]['choice']['originalH']-np.arange(len(frames))
    z = np.exp(-.5*((h[:,None]-KNOTS)/1.67)**2)
    return z/np.maximum(1.,z.sum(1,keepdims=True))


def key(state):
    return np.clip((state[:24].reshape(3,8)[:,:3].sum(1).mean()-.45)/.32,-1.5,1.5)


def apply(x,b,origin,k,w):
    a = np.repeat(x[None],len(w),axis=0)
    y = b@w
    z = np.asarray(k).reshape(-1,1,1)
    d = y[:,:,:1]+z*y[:,:,1:2]+np.mean(origin)/14*y[:,:,2:3]
    a[:,:,2::11] += d.clip(-18,18)
    a[:,:,3::11] += y[:,:,3:4]
    a[:,:,5::11] += y[:,:,4:5]
    return a


def practice(files,mode):
    out = []
    for i,(e,read,old) in enumerate(common.episodes(files)):
        if i>=72:
            break
        p, = e['p']
        if not e['frames'] or mode=='weak' and p[109]>=.7:
            continue
        state = pair.run.start(1)[0]
        state[:24] = read['initial'][0]
        out.append((e,state,old['active']['pitch'][0],fit.baseline(e),basis(e)))
    return out


def grade(low,power,h,deadline):
    high = ((h[...,1:,3]>0)&(h[...,1:,3]<deadline)&(h[...,1:,0]>.05)&
            (h[...,1:,1]>=.050)).cumprod(-1).sum(-1)
    first,second = low[...,0],low[...,1]
    # A smooth incentive for two good flights, even where the second is still too low.
    margin = .65*np.minimum(first/60,1)+1.05*np.minimum(second/55,1)
    score = margin+.43*power+.35*high+.45*(first>=45)+.55*(second>=45)
    diff = score-score[:,:1]
    diff -= .65*np.maximum(0.,(power[:,:1]>0).astype(float)-(power>0))
    return .25*diff[0]+.35*diff.mean(0)+.40*diff.min(0)


def value(sample,w,play,sim):
    changes,measurements = [],[]
    for e,state,tape,x,b in sample:
        p, = e['p']
        a = apply(x,b,e['origin'],key(state),w)
        u,q = play(p,e,a,np.repeat(state[None],len(w),axis=0))
        np.testing.assert_array_equal(u[0,:,1:4],tape)
        common.validate(e,u)
        h = np.stack([sim(fit.timing.desynchronize(p,k),u,e['setup']) for k in study.PHASES])
        low,power = study.height(h,e['deadline'])
        y = grade(low,power,h,e['deadline'])
        cost = common.base.motion.motion(e,q,u)[0]
        changes.append((y+.38*np.minimum(y,0.)-.28*(cost-cost[0]))*(1.6 if p[109]<.7 else 1.))
        measurements.append([power[0],low[0,:,0]>=45,low[0,:,1]>=45,low[:,:,1].min(0)>=45])
    return np.mean(changes,axis=0)-.0001*(w*w).mean((1,2)),np.sum(measurements,axis=0)


def inputs():
    return [*study.inputs(),Path(__file__),ROOT/'PROTOCOL.md']


def train(mode):
    assert mode in MODES
    files = inputs()
    sample = practice(files,mode)
    rng = np.random.default_rng(178100)
    mean = best = np.zeros(SHAPE)
    sigma = np.broadcast_to([4.7,4.7,2.6,2.7,1.6],SHAPE)
    log = []
    with pair.runtime() as (play,sim):
        for i in range(28):
            noise = rng.normal(size=(24,*SHAPE))
            batch = np.concatenate(([np.zeros(SHAPE),best,mean],mean+sigma*noise,mean-sigma*noise)).clip(-16,16)
            scores,n = value(sample,batch,play,sim)
            order = np.argsort(-scores,kind='stable')
            best = batch[order[0]]
            elite = batch[order[:7]]
            mean = .27*mean+.73*elite.mean(0)
            sigma = np.maximum(.13,.50*sigma+.50*elite.std(0))
            log.append(dict(step=i,score=float(scores.max()),hits=n[:,order[0]].tolist(),
                            prior=n[:,0].tolist(),cpu=cpu()))
            print(mode,log[-1],flush=True)
    with (ROOT/f'{mode}.json').open('x') as f:
        json.dump(dict(mode=mode,w=best.tolist(),log=log,pins=src.pins(files),cpu=cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    train(sys.argv[1])
