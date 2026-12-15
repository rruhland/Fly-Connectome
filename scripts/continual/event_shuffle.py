"""CL180 supplementary comparison. Match all frame and class counts."""
from pathlib import Path
from time import process_time
import numpy as np
from .visible_events import ROOT, score, TRAIN, TEST, digest, _read, _write, proxy
from .event_transfer import Teacher, patches


def models(data):
    rng = [np.random.default_rng(180000+i) for i in range(64)]
    teachers = [Teacher() for _ in range(65)]
    for game in TRAIN:
        d = data[game]
        for e,center in zip(d['events'][:,0],d['xy'][:,0],strict=True):
            xy,f,_ = patches(e)
            if not len(xy) or not np.isfinite(center).all():
                continue
            r = np.linalg.norm(xy-center,axis=1)
            pos,neg = np.flatnonzero(r<=4), np.flatnonzero(r>10)
            if not len(pos) or not len(neg):
                continue
            use = np.r_[pos,neg]
            teachers[0].observe(xy,f,center)
            for t,g in zip(teachers[1:],rng,strict=True):
                t.observe(xy[use],f[g.permutation(use)],center)
    assert all(t.n==30 for t in teachers)
    return np.column_stack([t.read()[0] for t in teachers])


def report():
    path = ROOT/'results.json'
    result = _read(path)
    assert all(digest(k)==v for k,v in result['pins'].items())
    start = process_time()
    data = {}
    for game in TRAIN+TEST:
        with np.load(ROOT/f'pairs-{game}.npz') as d:
            data[game] = dict(d)
    weights = models(data)
    panels = []
    for k,panel in enumerate(result['panels']):
        hits = np.zeros(65,dtype=int)
        row = iter(panel['rows'])
        for game in TEST:
            for e,mask in zip(data[game]['events'][:,k],data[game]['mask'][:,k],strict=True):
                xy,f,_ = patches(e)
                pred = xy[np.argmax(f@weights,axis=0)]
                assert pred[0].tolist()==next(row)['proposals']['three']
                pixels = np.argwhere(mask)[:,::-1]
                hits += [proxy.near_ball(v,pixels,8) for v in pred]
        assert hits[0]==panel['overall']['methods']['three']['hits']
        panels.append(dict(actual=int(hits[0]),shuffled=hits[1:].tolist(),
                           quantiles=np.percentile(hits[1:],[0,25,50,75,100]).tolist(),
                           matched=int(np.sum(hits[1:]>=hits[0]))))
    return dict(panels=panels,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f)
                      for f in (path,ROOT/'CONTROL.md',Path(__file__))})


if __name__=='__main__':
    r = report()
    _write(ROOT/'shuffle.json',r)
    print(r['cpu'],[(p['actual'],p['quantiles'],p['matched']) for p in r['panels']])
