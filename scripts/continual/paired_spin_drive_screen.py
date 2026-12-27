"""CL1699. Unaltered fixed films and chronological arm belief."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import paired_spin_drive_film as movies
from .paired_spin_drive_film import ROOT, train, fit, run, src, ref, timing

NAMES = ('base','shoulder','paired','original','fixed','reset','snapshot','opposite')


def batch(play,e,bank,w):
    # Only switch which response evidence informs the learner.
    from .contact_span_screen import swap
    if e['r']['offer']>0:
        swap(bank[-1])
    bank[4:6] = run.start(2)
    before = bank[6:7].copy()
    x = train.correct(w,e)
    p = e['p'][0]
    u,q = play(p,e,x,bank)
    for i,method,m in ((4,'fixed',run.start(1)),(6,'snapshot',before)):
        u[i:i+1],q[i:i+1] = play(p,e,x[i:i+1],m,learning=method)
    bank[6:7] = before
    if e['panel'] in ('recent','shared','replica'):
        np.testing.assert_array_equal(u[0],e['tape'])
    if e['r']['offer']==0:
        np.testing.assert_array_equal(u[2],u[5])
        np.testing.assert_array_equal(u[2],u[7])
    fit.motor.check_commands(e,u)
    return u,q


def trial(sim,play,hist,w):
    bank = run.start(len(w))
    for e in hist:
        u,q = batch(play,train.prepare(e),bank,w)
        p,r = e['p'][0],e['r']
        end = e['deadline']
        def evaluate(k):
            return sim(timing.desynchronize(p,k),u,e['setup'])
        y = evaluate(0)
        if e['panel'] in ('recent','shared','replica'):
            np.testing.assert_allclose(y[0,y[0,:,3]>0,:5],np.array(r['expected']).reshape(-1,5),
                                       atol=1.e-7,rtol=0)
        n,high = [run.fit.prev.count(y,end,mm) for mm in (45,50)]
        floor = np.minimum(n,np.minimum(*[run.fit.prev.count(evaluate(k),end) for k in (-6,6)]))
        a,b,c = train.motion(e,q,u)[1:] if e['frames'] else [np.zeros(len(w))]*3
        yield dict(seed=r['seed'],level=p[109],offer=r['offer'],group=r['group'],
                   hits=n.tolist(),high=high.tolist(),floor=floor.tolist(),
                   turns=a.tolist(),issued=b.tolist(),tail=c.tolist(),
                   second=y[:,1,:5].tolist(),third=y[:,2,:5].tolist(),
                   changed=(u!=u[0]).any((1,2)).tolist())


def summary(rows,names=NAMES):
    results = {}
    for i,key in enumerate(names):
        n = np.array([r['hits'][i] for r in rows])
        base = np.array([r['hits'][0] for r in rows])
        missed = [r['seed'] for r in rows if r['hits'][0] and not r['hits'][i]]
        omission = [int((n-base).sum()-(n[j:j+6]-base[j:j+6]).sum()) for j in range(0,len(rows),6)]
        results[key] = dict(hits=int(n.sum()),gain=int((n-base).clip(min=0).sum()),
             lost=int((base-n).clip(min=0).sum()),missed=missed,omit=omission,
             initial=sum(r['hits'][i] for r in rows if r['offer']==0),
             weak=sum(r['hits'][i] for r in rows if r['level']<.7),
             peak=max(r['tail'][i] for r in rows),
             reached=[int(sum(n>=k)) for k in (1,2,3,4,8)],
             **{k:int(sum(r[k][i] for r in rows)) for k in ('high','floor','turns','issued','changed')})
    return results


def report(name,rows,names=NAMES):
    stats = summary(rows,names)
    for k,s in stats.items():
        print(name,k,*[s[v] for v in ('hits','high','floor','turns','issued','weak','initial')],
              s['reached'][:3],s['missed'],s['gain'],s['lost'],round(s['peak'],2))
    return stats


def main():
    files = [ROOT/'PROTOCOL.md',*(Path(m.__file__) for m in (train,fit,timing,movies,fit.screen)),
             fit.FIT,*run.sources()]
    params = []
    for k in train.MODES:
        f = ROOT/f'{k}.json'
        files.append(f)
        d = json.loads(f.read_bytes())
        assert src.pins(list(map(Path,d['pins'])))==d['pins']
        params.append(np.array(d['weights']))
    w = np.stack([np.zeros_like(params[0]),train.SHOULDER,*params,*([params[0]]*4)])
    data,stats = {},{}
    with fit.runtime() as (play,sim):
        for panel,histories in movies.streams(files):
            rows = [r for hist in histories for r in trial(sim,play,hist,w)]
            assert len(rows)==24
            data[panel] = rows
            stats[panel] = report(panel,rows)
    stats['total'] = report('total',sum(data.values(),[]))
    with (ROOT/'screen.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(stats=stats,rows=data,names=NAMES,pins=src.pins(files),
                           cpu=ref.job.cpu()),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
