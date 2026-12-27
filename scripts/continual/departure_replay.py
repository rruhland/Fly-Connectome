"""CL1658. Fixed-image tests with feedback, motion controls and miss receipts."""
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import departure_motion as study
from .departure_motion import ROOT, MODES, run, src, train, ref, law, fork


def readout(w):
    a = np.repeat(w[None],len(MODES),axis=0).reshape(len(MODES),-1,8)
    a[0] = 0.
    a[2,:,1:4] = 0.
    a[3,:,1:4] *= -1.
    return a.reshape(len(a),-1)


def extended(play,sim,check,data,w,screen):
    rows = []
    for history in data:
        for arm in range(2 if screen else 4):
            base = run.start(len(w))
            m = base.copy()
            for e in history:
                p = study.response(e,arm)
                study.prepare(e)
                x = study.motor(e,w)
                m[-1] = base[-1]
                u,q = play(p,e,x,m)
                m[-2] = base[-2]
                u[-2:-1],q[-2:-1] = play(p,e,x[-2:-1],m[-2:-1],learning='fixed')
                if e['r']['offer']==0:
                    np.testing.assert_array_equal(u[1],u[-1])
                study.check_commands(e,u)
                y = sim(p,u,e['setup'])
                original = check(p,u,e['setup'])
                np.testing.assert_array_equal(y[:,:,3],original[:,:,3])
                np.testing.assert_array_equal(y[y[:,:,3]>0],original[original[:,:,3]>0])
                n = run.fit.prev.count(y,e['deadline'])
                np.testing.assert_array_equal(n,run.fit.prev.count(original,e['deadline']))
                rows.append(dict(seed=e['r']['seed'],group=e['r']['group'],offer=e['r']['offer'],
                           level=p[109],arm=arm,panel=e['panel'],hits=n.tolist(),deadline=e['deadline'],
                           score40=run.fit.prev.count(y,e['deadline'],40).tolist(),
                           distance=y[:,2,2].tolist(),third=y[:,2,:4].tolist(),
                           early=y[:,1,:4].tolist(),start=e['r']['start'],stop=e['stop'],
                           diff=(u!=u[:1]).any(axis=(1,2)).tolist()))
    return rows


def summarize(rows):
    a = np.array([r['hits'] for r in rows])
    stats = {}
    for j,m in enumerate(MODES):
        n = a[:,j]
        delta = n-a[:,0]
        stats[m] = dict(hits=int(n.sum()),at40=sum(r['score40'][j] for r in rows),
            reached=[int((n>=i).sum()) for i in range(1,5)],gain=int(delta.clip(min=0).sum()),
            lost=int((-delta).clip(min=0).sum()),groups=[sum(r['hits'][j] for r in rows if r['group']==k)
                   for k in range(4)],first=sum(r['hits'][j] for r in rows if r['offer']==0),
            missed=sum(r['distance'][j]>.076 for r in rows if r['hits'][j]>=1))
    return stats


def main():
    path = ROOT/'fit.json'
    fit = json.loads(path.read_bytes())
    assert src.pins(list(map(Path,fit['pins'])))==fit['pins']
    files = [Path(__file__),path]
    w = readout(np.array(fit['w']))
    with ExitStack() as stack:
        check = stack.enter_context(law.runtime(fork))
        play = stack.enter_context(run.runtime())
        with patch.object(law,'source',lambda _:study.source()):
            sim = stack.enter_context(law.runtime(fork))
        practice = extended(play,sim,check,train.histories(files,False),w,False)
        screen = extended(play,sim,check,train.histories(files,True),w,True)
    for j in range(4):
        z = np.array([r['hits'][:2] for r in practice if r['arm']==j])
        assert z.sum(0).tolist()==fit['log'][-1]['hits'][j]
        assert (z>=2).sum(0).tolist()==fit['log'][-1]['pairs'][j]
    assert len(practice)==224 and len(screen)==96
    stats = dict(practice=summarize(practice),screen=summarize(screen))
    for panel in ('constant','both'):
        for k,arm in enumerate(train.ARMS):
            key = f'{panel}-{arm}'
            stats[key] = summarize([r for r in screen if r['panel']==panel and r['arm']==k])
    for key,items in stats.items():
        print(key,{k:x['hits'] for k,x in items.items()})
    with (ROOT/'replay.json.gz').open('xb') as f:
        import gzip
        f.write(gzip.compress(json.dumps(dict(practice=practice,screen=screen,stats=stats,
            cpu=ref.job.cpu(),pins=src.pins(files)),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
