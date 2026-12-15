"""CL226. Paired first-movement scores on the actual online player's histories."""
from pathlib import Path
from time import process_time
import numpy as np
from .arrival_writes import ROOT,ROLES,digest,_read,_write


def paired(rows,y,hit,other):
    def cases(mask):
        return [r['launch'] for i,r in enumerate(rows) if mask[i]]
    return dict(saved=cases(y&~other),displaced=cases(other&~y),
                same_contact=cases(y&~other&hit),new_contact=cases(y&~other&~hit))


def panel(rows):
    y = np.array([r['award'] for r in rows],bool)
    hits = np.array([r['hit'] for r in rows],bool)
    ids = np.array([r['ids'] for r in rows])
    targets = np.array([r['target'] for r in rows])
    forecasts = np.array([r['predictions'] for r in rows])
    np.testing.assert_allclose(forecasts[:,0]*2,forecasts[:,1]+forecasts[:,5],rtol=0,atol=1.e-12)
    assert len(set(r['launch'] for r in rows))==len(rows)
    scores = {}
    for j,k in enumerate(ROLES):
        legal = y[:,j,0]
        scores[k] = dict(first=int(legal[0]),five=int(legal[:5].sum()),hit=int(hits[:,j].sum()),legal=int(legal.sum()),
            stable=int(y[:,j].all(1).sum()),vs_frozen=paired(rows,legal,hits[:,1],y[:,1,0]),
            online_vs=paired(rows,y[:,2,0],hits[:,j],legal))
        if j:
            err = np.linalg.norm((targets-forecasts[:,j-1])[:,:3]*[1.,1.,4.],axis=1)*1000
            scores[k].update(median_mm=float(np.median(err)),mean_mm=float(np.mean(err)),
                             switches=int(sum(ids[:,j-1]!=ids[:,0])))
    return dict(n=len(rows),scores=scores)


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    panels = []
    cpu = branches = 0
    for group in range(2):
        path = ROOT/f'panel-{group}.json'
        files.add(path)
        record = _read(path)
        assert all(digest(k)==v for k,v in record['pins'].items())
        assert record['roles']==list(ROLES)
        panels.append(panel(record['rows']))
        cpu += record['cpu']
        branches += record['branches']
    def better(control,key='legal'):
        return all(p['scores']['online'][key]>p['scores'][control][key] for p in panels)
    def stable(k):
        return sum(p['scores'][k]['stable'] for p in panels)
    def positive(control):
        v = [p['scores']['online']['legal']-p['scores'][control]['legal'] for p in panels]
        return min(v)>0 and sum(v)>1
    return dict(panels=panels,branches=branches,cpu=cpu+process_time()-start,
        carry=all(better(k) and stable('online')>=stable(k) for k in ('frozen','mirror')),
        benefit_from_wins=positive('faults'),benefit_from_faults=positive('wins'),faster=better('cold','five'),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k not in ('panels','pins')})
    for p in d['panels']:
        print(p['n'])
        for k,s in p['scores'].items():
            print(k,s['first'],s['five'],s['hit'],s['legal'],s['stable'],round(s.get('median_mm',0),1),
                  s.get('switches'),s['online_vs']['saved'],s['online_vs']['displaced'])
