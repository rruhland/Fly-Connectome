"""Reissue cross-panel readouts and compare with identical unmodified cuts."""
from pathlib import Path
import numpy as np
from . import inverse_transfer as job
from .inverse_transfer import ROOT,ROLES,_read,_write,digest


def score(rows,i):
    before = [r['outcomes'][0] for r in rows]
    after = [r['outcomes'][i] for r in rows]
    pairs = list(zip(before,after,strict=True))
    return dict(hit=sum(b['hit'] for b in after),legal=sum(bool(b['side']) for b in after),
         target=sum(b['side']==r['sign'] for r,b in zip(rows,after,strict=True)),stable=sum(b['stable'] for b in after),
         saved=sum(bool(b['side']) and not a['side'] for a,b in pairs),
         lost=sum(bool(a['side']) and not b['side'] for a,b in pairs),
         same=sum(a['side']==b['side'] for a,b in pairs),
         short=sum(r['short'] and bool(b['side']) for r,b in zip(rows,after,strict=True)))


def report():
    files = {Path(__file__)}
    groups = [[],[]]
    cpu = 0.
    for i in range(4):
        path = ROOT/f'case-{i}.json.gz'
        files.add(path)
        d = _read(path)
        cpu += d['cpu']
        assert all(digest(k)==v for k,v in d['pins'].items())
        for r,b in zip(d['rows'],_read(job.trial.ROOT/path.name)['rows'],strict=True):
            assert r['panel']==i//2 and all(r[k]==b[k] for k in ('leg','id','short','sign'))
            assert r['outcomes'][0]==b['outcomes'][0] and r['outcomes'][-1]==b['outcomes'][21]
            if r['label'] is None:
                assert job.label(b) is None
            else:
                np.testing.assert_allclose(job.label(b),r['label'],atol=1.e-10)
            groups[i//2].append(r)
    assert not {r['id'] for r in groups[0]}&{r['id'] for r in groups[1]}
    assert list(map(len,groups))==[31,39]
    for i,rows in enumerate(groups):
        X,Y = map(np.stack,zip(*[(r['feature'],r['label']) for r in groups[1-i] if r['label'] is not None]))
        for r in rows:
            pred = job.estimate(np.array(r['feature']),X,Y)
            np.testing.assert_allclose(pred,r['pred'],atol=1.e-10)
            z = job.transfer(pred,Y.mean(0))+job.controls(pred,r['label'])
            np.testing.assert_allclose(z,r['z'],atol=1.e-10)
    scores = {k:[score(rows,i) for rows in groups] for i,k in enumerate(ROLES)}
    gains = [k for k in ROLES if all(a['legal']>b['legal'] for a,b in zip(scores[k],scores['base']))]
    stable = lambda k:sum(a['stable'] for a in scores[k])
    passing = [k for k in ('imitate','separate') if k in gains and stable(k)>max(stable('base'),stable('mean'))]
    return dict(cpu=cpu,branches=sum(r['branches'] for rows in groups for r in rows),scores=scores,
           gains=gains,passing=passing,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['branches'],d['passing'])
    for k,v in d['scores'].items():
        print(k,*[[a[j] for a in v] for j in ('hit','legal','stable','target','saved','lost','short')])
