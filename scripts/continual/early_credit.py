"""CL1629. Learn paired effects of short pitch commands at the first revision."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import pair_leverage as job
from .pair_leverage import run, train, ref, src, law, fork, MENU, trial

ROOT = Path('artifacts/cl1629_early_credit')
ACTIONS = tuple(i for i,m in enumerate(MENU) if m[0]<=0)
NEW = {'proximal':(.75,1.5,0.), 'distal_mix':(.5,0.,1.5)}
VARIANTS = 16
VISION = 5
TREES = 64


def delayed(p,lags):
    out = p.copy()
    for row,d in zip(out[31:58].reshape(3,9),lags,strict=True):
        row[:8] = np.interp(np.arange(1,9)-d,np.arange(10),np.r_[0.,row])
    return out


def variants(e,random):
    samples = [job.response(e,k,None) for k in job.PRACTICE]
    for i,(lags,sign) in enumerate(random):
        p = delayed(e['p'][i%2],lags)
        p[106] *= sign
        samples.append(p)
    return samples


def inputs(frames,origin,u,q):
    """End frames and readings at the cue, commands immediately before it."""
    c,b = frames[-1]['choice'],frames[-1]['opening']
    y = next((s['y'] for t in reversed(frames) for s in reversed(t['obs']['samples'])
              if s is not None),None)
    assert y is not None and len(q)==len(frames) and len(u)==len(frames)+1
    incoming = b['rise']/b['ratio']
    visual = [c['originalH'],c['ratio'],incoming,incoming*c['ratio'],y]
    # Physical displacements are in encoder counts. No unquantized plant states.
    measured = q[:,6:9]/run.STEP
    return np.r_[visual,u[-1]-origin,measured[-1]-measured[0],u[-1]-measured[-1],
                 u[-1]-u[-2],measured[-1]-measured[max(0,len(q)-2)],q[-1,3:6]]


def effects(y,end):
    n = run.fit.prev.count(y,end).clip(max=2)
    time = y[:,1:3,3]
    rise = np.where((time>0)&(time<end),y[:,1:3,1],0.)
    val = n+(n==2).astype(float)+.1*np.clip((rise-.045)/.02,-1,1).sum(1)
    return val-val[0]-np.maximum(0,n[0]-n)


def samples(files,play,sim,checks):
    rng = np.random.default_rng(162900)
    for history in train.histories(files,False):
        random = list(zip(rng.uniform(0,1.5,(VARIANTS-3,3)),rng.choice([-1,0,1],VARIANTS-3)))
        prior = run.start(VARIANTS)
        for e in history:
            r = e['r']
            lo = r['start']
            t = job.cue_times(e)[0]
            assert lo is not None and t is not None
            cut = lo+t
            keep = e['frames'][t]['choice']['ratio']<.75
            x = job.contexts(e,[t,None,None])[:len(ACTIONS) if keep else 1]
            xs,ys = [],[]
            for j,p in enumerate(variants(e,random)):
                m = np.repeat(prior[j:j+1],len(x),axis=0)
                u,q = play(p,e,x,m,detail=True)
                job.check_commands(e,u)
                prior[j] = m[0]
                if j<3:
                    old = checks[job.PRACTICE[j],e['panel'],r['seed']]
                    np.testing.assert_array_equal(u[0,:,1:4],old['base'])
                if not keep:
                    continue
                assert np.all(u[:,:cut]==u[0,:cut]) and np.all(q[:,:cut+1]==q[0,:cut+1])
                f = inputs(e['frames'][:t+1],e['origin'],u[0,lo-2:cut,1:4],q[0,lo:cut+1])
                y = sim(p,u,e['setup'])
                if j<3:
                    np.testing.assert_array_equal(run.fit.prev.count(y,e['deadline']),old['scores'][:len(x)])
                xs.append(f)
                ys.append(effects(y,e['deadline']))
            if keep:
                yield dict(seed=r['seed'],panel=e['panel'],group=r['group'],
                           x=np.stack(xs).tolist(),effects=np.stack(ys).tolist())
        print('history',e['panel'],r['group'],ref.job.cpu(),flush=True)


def fit(x,y):
    """Multioutput extremely randomized trees with no bootstrap or extrapolation."""
    rng = np.random.default_rng(162901)
    def split(a,b,depth):
        def leaf():
            return [b.mean(0).tolist()]
        if len(a)<16 or depth>=8:
            return leaf()
        cuts = rng.uniform(a.min(0),a.max(0))
        left = a<cuts
        n = left.sum(0)
        ok = (n>=8)&(len(a)-n>=8)
        if not ok.any():
            return leaf()
        # Between-child sum of squares relative to the parent mean.
        centered = left.T@(b-b.mean(0))
        gain = (centered**2).sum(1)*len(a)/np.maximum(1,n*(len(a)-n))
        gain[~ok] = -1.
        j = int(gain.argmax())
        if gain[j]<1.e-12:
            return leaf()
        take = left[:,j]
        return [j,float(cuts[j]),split(a[take],b[take],depth+1),
                split(a[~take],b[~take],depth+1)]
    return [split(x,y,0) for _ in range(TREES)]


def predict(forest,x):
    leaves = []
    for node in forest:
        while len(node)>1:
            node = node[2] if x[node[0]]<node[1] else node[3]
        leaves.append(node[0])
    out = np.mean(leaves,axis=0)
    assert out[0]==0.
    return out


def models(records):
    x = np.concatenate([r['x'] for r in records])
    y = np.stack([r['effects'] for r in records])
    normal = y.reshape(len(x),-1)
    wrong = np.roll(y,1,axis=1).reshape(len(x),-1)
    return dict(full=fit(x,normal),vision=fit(x[:,:VISION],normal),wrong=fit(x,wrong),
                pooled=[[normal.mean(0).tolist()]])


def main():
    source = job.ROOT/'practice.json.gz'
    old = json.loads(gzip.decompress(source.read_bytes()))
    files = [Path(k) for k in old['pins']]
    assert src.pins(files)==old['pins']
    files += [Path(__file__),ROOT/'PROTOCOL.md',source]
    checks = {(r['arm'],r['panel'],r['seed']):r for r in old['rows']}
    assert ACTIONS==tuple(range(46))
    with run.runtime() as play, law.runtime(fork) as sim:
        records = list(samples(files,play,sim,checks))
    forests = models(records)
    job.write(ROOT/'fit.json.gz',dict(records=records,forests=forests,pins=src.pins(files),
                                    cpu=ref.job.cpu()))
    print('practice',len(records),ref.job.cpu())


if __name__=='__main__':
    main()
