"""CL1773. Use past optical revisions to learn the early rate response."""
import json
from pathlib import Path

import numpy as np

from . import strike_revision as common
from .strike_revision import base
from . import landing_gain as late

ROOT = Path('artifacts/cl1773_rebound_memory')
KNOTS = np.array([8.,4.,1.,-3.,-7.,-11.])
SHAPE = (6,5)
cpu = late.cpu


def label(e):
    if e['cut']==e['stop']:
        return None
    k = e['cut']-e['r']['start']
    assert e['ratio']==e['frames'][k]['choice']['ratio']
    return int(e['ratio']>.71)


def design(e):
    h = np.asarray([f['choice']['originalH'] for f in e['frames']])
    m = np.exp(-.5*((h[:,None]-KNOTS)/1.65)**2)
    return m/np.maximum(1.,m.sum(1,keepdims=True))


def apply(x,b,w):
    a = np.repeat(x[None],len(w),axis=0)
    if len(x):
        rates = b@w
        a[:,:,2::11] += rates[:,:,:3]
        a[:,:,3::11] += rates[:,:,3:4]
        a[:,:,5::11] += rates[:,:,4:5]
    return a


def cases(files,practice):
    for i,(e,r,old) in enumerate(common.episodes(files)):
        if practice and i>=72:
            break
        if not practice and i<72:
            continue
        state = base.run.start(1)[0]
        state[:24] = r['initial'][0]
        yield e,state,base.fit.baseline(e),design(e),old,label(e)


def value(data,w,play,sim):
    changes,totals = [],[]
    for e,state,x,b,old,_ in data:
        p, = e['p']
        u,q = play(p,e,apply(x,b,w),np.repeat(state[None],len(w),axis=0))
        np.testing.assert_array_equal(u[0,:,1:4],old['active']['pitch'][0])
        common.validate(e,u)
        n,high = late.pair.trial.library.grades(base,sim,p,e,u,(-6,0,6))
        totals.append(n[1])
        t = .48*n+.52*high+.5*(n>0)+.35*(n>1)
        score = .38*t[1]+.22*t.mean(0)+.4*t.min(0)
        d = score-score[0]
        cost = base.motion.motion(e,q,u)[0]
        changes.append(d+.85*np.minimum(0.,d)-.38*(cost-cost[0]))
    return np.mean(changes,0)-.0004*(w*w).mean((1,2)),np.sum(totals,0)


def inputs():
    return [*common.inputs(),ROOT/'PROTOCOL.md',Path(__file__),Path(common.__file__),
            Path(late.__file__),Path(late.pair.trial.library.__file__)]


def main():
    files = inputs()
    tapes = list(cases(files,True))
    rng = np.random.default_rng(177300)
    trained = []
    with base.fit.runtime() as (play,sim):
        for band in (0,1):
            data = [r for r in tapes if r[-1]==band]
            mean = np.zeros(SHAPE)
            best = mean.copy()
            log = []
            sigma = np.broadcast_to([3.,3.,3.,1.6,1.4],SHAPE)
            for k in range(18):
                z = rng.normal(size=(24,*SHAPE))
                z[:,:,:3] += .75*rng.normal(size=(24,6,1))
                batch = np.concatenate(([np.zeros(SHAPE),mean,best],mean+sigma*z,mean-sigma*z)).clip(-10.,10.)
                score,n = value(data,batch,play,sim)
                rank = np.argsort(-score,kind='stable')
                j = rank[0]
                elite = batch[rank[:7]]
                best = batch[j]
                mean = .3*mean+.7*elite.mean(0)
                sigma = np.maximum(.12,.45*sigma+.55*elite.std(0))
                log.append(dict(band=band,round=k+1,score=float(score[j]),base=int(n[0]),
                                count=int(n[j]),cpu=cpu()))
                print(log[-1],flush=True)
            trained.append(dict(band=band,n=len(data),w=best.tolist(),log=log))
    with (ROOT/'fit.json').open('x') as f:
        json.dump(dict(models=trained,pins=base.src.pins(files),cpu=cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
