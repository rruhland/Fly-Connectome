"""CL1688. Chronological rollout under matched recorded vision."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import branch_rates as train, retained_effect_film as film
from .branch_rates import ROOT,src,screen,run,ref,motor,timing

MODES = ('base','fast','delay','erase','reverse','fixed','reset','snapshot','wrong')


def load(files):
    weights = {}
    for mode in train.MODES:
        f = ROOT/f'{mode}.json'
        files.append(f)
        data = json.loads(f.read_bytes())
        assert src.pins(list(map(Path,data['pins'])))==data['pins']
        weights[mode] = np.asarray(data['weights'])
    return weights


def commands(play,e,bank,w):
    x = train.baseline(e)
    z = {k:train.design(e,k) for k in ('fast','delay','reverse')}
    def correction(policy,cue):
        return train.rates(x,z[cue],w[policy][None])[0]
    fast = correction('fast','fast')
    batch = np.stack([x,fast,correction('delay','delay'),correction('fast','delay'),
                      correction('fast','reverse'),fast,fast,fast,fast])
    if e['r']['offer']>0:
        screen.swap(bank[-1])
    bank[5:7] = run.start(2)
    snapshot = bank[7:8].copy()
    p = e['p'][0]
    u,q = play(p,e,batch,bank)
    u[5:6],q[5:6] = play(p,e,batch[5:6],run.start(1),learning='fixed')
    u[7:8],q[7:8] = play(p,e,batch[7:8],snapshot,learning='snapshot')
    bank[7:8] = snapshot
    motor.check_commands(e,u)
    np.testing.assert_array_equal(u[0],e['tape'])
    if e['r']['offer']==0:
        np.testing.assert_array_equal(u[1],u[6])
        np.testing.assert_array_equal(u[1],u[8])
    return u,q


def trial(play,sim,w,hist):
    bank = run.start(len(MODES))
    for e in hist:
        u,q = commands(play,e,bank,w)
        p,r = e['p'][0],e['r']
        def grade(t):
            return sim(timing.desynchronize(p,t),u,e['setup'])
        y = grade(0)
        actual = y[0,y[0,:,3]>0,:5]
        np.testing.assert_allclose(actual,np.array(r['expected']).reshape(-1,5),atol=1.e-7,rtol=0)
        end = e['deadline']
        n = run.fit.prev.count(y,end)
        floor = np.min([n,*(run.fit.prev.count(grade(t),end) for t in (-6,6))],axis=0)
        i,ratio = train.evidence(e['frames'])
        rapid = screen.movement(e,q)
        if e['frames']:
            t = r['start']
            np.testing.assert_array_equal(train.turns(q[:,t-1:e['stop']]),rapid)
            advance = e['cut']-t-i
        else:
            advance = None
        yield dict(seed=r['seed'],offer=r['offer'],group=r['group'],level=p[109],
              hits=n.tolist(),floor=floor.tolist(),high=run.fit.prev.count(y,end,50).tolist(),
              turns=rapid,second=y[:,1,:5].tolist(),third=y[:,2,:5].tolist(),
              shift=advance,ratio=ratio,changed=(u!=u[0]).any((1,2)).tolist())


def summarize(rows):
    n = np.array([r['hits'] for r in rows])
    out = {}
    for i,name in enumerate(MODES):
        v,d = n[:,i],n[:,i]-n[:,0]
        out[name] = dict(hits=int(v.sum()),reached=[int((v>=j).sum()) for j in (1,2,3,4,8)],
            weak=sum(r['hits'][i] for r in rows if r['level']==.62),
            initial=sum(r['hits'][i] for r in rows if r['offer']==0),
            rooms=[sum(r['hits'][i] for r in rows if r['group']==j) for j in range(4)],
            gain=int(d.clip(min=0).sum()),lost=int((-d).clip(min=0).sum()),
            missed=[r['seed'] for r in rows if r['hits'][0] and not r['hits'][i]],
            **{k:sum(r[k][i] for r in rows) for k in ('floor','high','turns','changed')})
    return out


def main():
    files = [Path(__file__),Path(train.__file__),Path(screen.__file__),*run.sources()]
    w = load(files)
    data,stats = {},{}
    with train.runtime() as (play,sim):
        for panel in ('shared','replica'):
            rows = [r for h in film.histories(files,panel) for r in trial(play,sim,w,h)]
            assert len(rows)==24
            data[panel] = rows
            stats[panel] = s = summarize(rows)
            for k,d in s.items():
                print(panel,k,d['hits'],d['reached'][:3],d['floor'],d['high'],d['turns'],d['missed'])
    out = dict(rows=data,stats=stats,pins=src.pins(files),modes=MODES,cpu=ref.job.cpu())
    with (ROOT/'screen.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
