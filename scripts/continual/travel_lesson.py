"""CL1783. A movement contrast learned from earlier successful and failed actions."""
import json
from pathlib import Path

import numpy as np

from . import effort_shift as prev
from .effort_shift import first, study, cpu, pair, common, src, fit
from .rise_reserve_score import summary

ROOT = Path('artifacts/cl1783_travel_lesson')
EARLIER = study.ROOT/'results.json.gz'
KNOTS = np.arange(9.,-12.,-2.)
ACTORS = ['prior','learned','constant','reverse','fixed_prior','fixed_learned','hindsight']


def design(frames):
    if not frames:
        return np.empty((0,len(KNOTS)))
    h = frames[0]['choice']['originalH']-np.arange(len(frames))
    z = np.exp(-.5*((h[:,None]-KNOTS)/1.35)**2)
    return z/np.maximum(1.,z.sum(1,keepdims=True))


def directions(training,earlier):
    out = [np.zeros(len(KNOTS))]
    sources = []
    weak = [s for s in training if s[0]['p'][0][109]<.70]
    for (e,_,tape,_),r in zip(weak,earlier['rows'][:36],strict=True):
        assert e['r']['seed']==r['seed']
        if np.asarray(r['power'])[:,2].min()<2:
            continue
        assert r['quiet'][2]
        b = design(e['frames'])
        start,stop = r['start'],e['stop']
        u = np.asarray(r['pitch'])
        np.testing.assert_array_equal(u[0],np.array(tape)[:,1:4])
        v = np.diff((u[2]-u[0])[start-1:stop].mean(1))
        w = np.linalg.solve(b.T@b+.12*np.eye(b.shape[1]),b.T@v)
        sources.append(r['seed'])
        out.extend(scale*w for scale in (.5,1.,1.75))
    return np.array(out),sources


def key(state,origin,h):
    r = first.key(state)
    pos = np.mean(origin)
    return np.array([r,h,pos,(h-3.)*8.*(.45+.32*r)+pos])


def fit_rule(keys,scores):
    pooled = scores.sum(0)
    j = pooled.argmax()
    best = dict(feature=-1,threshold=0.,left=j,right=j,constant=j,value=pooled[j])
    for k,col in enumerate(keys.T):
        for a,b in zip(np.unique(col)[:-1],np.unique(col)[1:],strict=True):
            t = .5*(a+b)
            mask = col<t
            if min(mask.sum(),(~mask).sum())<6:
                continue
            x,y = scores[mask].sum(0),scores[~mask].sum(0)
            v = x.max()+y.max()-.75
            if v>best['value']:
                best = dict(feature=k,threshold=t,left=x.argmax(),right=y.argmax(),constant=j,value=v)
    return best


def select(key,rule):
    if key[0]<=.20:
        return [0]*4
    left = key[rule['feature']]<rule['threshold']
    a,b = (rule['left'],rule['right']) if left else (rule['right'],rule['left'])
    return [0,a,rule['constant'],b]


def apply(x,d,w):
    a = np.repeat(x[None],len(w),axis=0)
    a[:,:,2::11] += (w@d.T)[:,:,None]
    return a


def score(r):
    n,tall = r['power'],r['heights']
    y = n+.5*(n>0)+.45*(n>=2)+.42*tall+.32*r['high']
    change = y-y[:,:1]
    delta = .35*change[0]+.35*change.min(0)+.30*change.mean(0)
    return (delta+.55*delta.clip(max=0)-.16*(r['issue']-r['issue'][0])
            -.24*(r['turn']-r['turn'][0])-.15*(r['tail']-r['tail'][0]).clip(min=0))


def evaluate(s,w,play,sim,rule):
    e,state,tape,panel = s
    p, = e['p']
    x = fit.baseline(e)
    k = key(state,e['origin'],e['frames'][0]['choice']['originalH'] if len(x) else 0.)
    a = apply(x,design(e['frames']),w)
    u,q = play(p,e,a,np.repeat(state[None],len(a),axis=0))
    np.testing.assert_array_equal(u[0],tape)
    d = study.stats(sim,e,p,u,q,study.PHASES)
    if rule is None:
        return dict(seed=e['r']['seed'],key=k,score=score(d),power=d['power'],turn=d['turn'])
    idx = select(k,rule)
    oracle = np.argmax(np.where(d['quiet'],score(d),-np.inf))
    v,t = play(p,e,a[idx[:2]],np.repeat(state[None],2,axis=0),learning='fixed')
    u,q = np.vstack([u[idx],v,u[[oracle]]]),np.vstack([q[idx],t,q[[oracle]]])
    results = study.stats(sim,e,p,u,q,[0,*range(-6,0),*range(1,7)])
    return dict(seed=e['r']['seed'],key=k,panel=panel,choice=idx,oracle=oracle,
                pitch=u[:,:,1:4],level=p[109],**results)


def inputs():
    return [*prev.inputs(),Path(__file__),EARLIER,Path(__file__).with_name('rise_reserve_score.py'),
            ROOT/'PROTOCOL.md']


def main():
    files = inputs()
    films = list(study.films(files))
    training,test = films[:72],films[72:]
    assert all(s[3] in (1750,1774) for s in test)
    earlier = pair.read(EARLIER)
    assert src.pins(list(map(Path,earlier['pins'])))==earlier['pins']
    w,sources = directions(training,earlier)
    with pair.runtime() as (play,sim):
        archive = [evaluate(s,w,play,sim,None) for s in training if prev.choose(s[1]) and s[0]['frames']]
        rule = fit_rule(np.stack([r['key'] for r in archive]),np.stack([r['score'] for r in archive]))
        rows = [evaluate(s,w,play,sim,rule) for s in test]
    stats = dict(all=summary(rows),weak=summary([r for r in rows if r['level']<.7]),
                 lively=summary([r for r in rows if r['level']>.7]))
    common.write(ROOT,dict(rows=rows,stats=stats,actors=ACTORS,w=w,rule=rule,
                           sources=sources,archive=archive),files)


if __name__=='__main__':
    main()
