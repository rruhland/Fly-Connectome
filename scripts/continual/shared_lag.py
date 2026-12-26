"""CL1619. Learn how the response of the whole arm changes direct joint rates."""
import json
from pathlib import Path

import numpy as np

from . import feedback_practice as train
from .feedback_practice import run,law,fork,ref,src

ROOT = Path('artifacts/cl1619_shared_lag')
LAGS = (0.,.5,1.5)
WIDTH = len(train.TIMES)*5


def shifted(p,lag):
    out = p.copy()
    a = out[31:58].reshape(3,9)
    for row in a:
        row[:8] = np.interp(np.arange(1,9)-lag,np.arange(10),np.r_[0.,row])
    return out


def integrated(m):
    return m[:,:24].reshape(-1,3,8)[:,:,:4]@np.arange(4.,0.,-1.)


def change(m,prior):
    return np.clip((integrated(m)-prior)/2.,-1.,1.)


def design(e,w):
    return train.phases(e)@w.reshape(-1,len(train.TIMES),5)


def inputs(e,d,f,mode='carry'):
    common = f.mean(1,keepdims=True)
    local = f-common
    if mode=='local':
        common *= 0.
    if mode=='common':
        local *= 0.
    if mode=='reverse':
        common *= -1.
    x = np.broadcast_to(e['x'],(len(f),*e['x'].shape)).copy()
    x[:,:,2::11] += (d[:,:,:1]+d[:,:,2:])*common[:,None]+d[:,:,1:2]*local[:,None]
    return x


def practice(play,sim,data,w,prior):
    n = len(w)
    total,rewards,prior_rows,lost,peaks = [],[],[],[],[]
    for batch in data:
        states = [run.start(n) for _ in LAGS]
        seen = False
        for e in batch:
            d = design(e,w)
            result = []
            for model,p in zip(states,e['shifted'],strict=True):
                f = change(model,prior)
                if seen:
                    prior_rows.append(f[0])
                u,q = play(p,e,inputs(e,d,f),model)
                result.append(train.measurements(e,q,u,sim(p,u,e['setup']),p))
            val,hits,tail = map(np.stack,zip(*result))
            total.append(hits)
            lost.append(np.maximum(0,hits[:,:1]-hits))
            peaks.append(tail)
            rewards.append(.64*val.mean(0)+.36*val.min(0))
            seen = True
    value = np.mean(rewards,axis=0)-.08*np.maximum(0.,np.max(peaks,axis=(0,1))-1.5)
    return value,np.sum(total,axis=0),np.sum(lost,axis=(0,1)),np.mean(prior_rows,axis=0)


def fit(play,sim,data):
    prior = integrated(run.start(1))
    for batch in data:
        for e in batch:
            e['shifted'] = [shifted(e['p'][0],d) for d in LAGS]
            assert e['r']['start'] is not None
    center = best = np.zeros(WIDTH)
    std = np.tile(np.array([2.,2.,1.,1.,1.]),len(train.TIMES))
    init = std.copy()
    rng = np.random.default_rng(161900)
    history = []
    for epoch in range(32):
        noise = rng.normal(size=(10,WIDTH))*std
        w = np.vstack([np.zeros(WIDTH),best,center,center+.5*noise[0],center+noise,center-noise])
        reward,hits,lost,constant = practice(play,sim,data,w,prior)
        elite = np.argsort(-reward,kind='stable')[:5]
        i = elite[0]
        best = w[i].copy()
        center = .28*center+.72*w[elite].mean(0)
        std = np.maximum(.12*init,.54*std+.46*w[elite].std(0))
        if epoch%8==7:
            std = np.maximum(std,.45*init)
        history.append(dict(epoch=epoch,before=hits[:,0].tolist(),after=hits[:,i].tolist(),
                     lost=int(lost[i]),score=float(reward[i]),base=float(reward[0]),cpu=ref.job.cpu()))
        if epoch%4==0:
            print(history[-1],flush=True)
    return dict(w=best.tolist(),history=history,average=constant.tolist())


def main():
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(train.__file__),Path(train.alt.__file__),*run.sources()]
    data = list(train.histories(files,False))
    assert sum(map(len,data))==56
    with run.runtime() as play,law.runtime(fork) as sim:
        result = fit(play,sim,data)
    with (ROOT/'fit.json').open('x') as f:
        json.dump(dict(result,pins=src.pins(files),cpu=ref.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
