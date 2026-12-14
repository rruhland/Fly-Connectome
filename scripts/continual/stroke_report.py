"""CL020. Matched movement comparison, always relative to unchanged TT2051."""
from pathlib import Path
import json

import numpy as np

from . import flight_stroke as study
from .flight_stroke import ROOT, ROLES, digest, read


def grade(y):
    return [dict(count=int(v.sum()), gained=int((v&~y[:,0]).sum()),
                 displaced=int((~v&y[:,0]).sum())) for v in y.T]


def stats(rows):
    hits = np.array([r['hits'] for r in rows])
    legal = np.array([r['awards'] for r in rows])
    assert legal.shape == hits.shape == (len(rows),3,len(ROLES))
    assert not (legal & ~hits).any()
    change = np.array([r['changes'] for r in rows])
    nominal, paired = grade(legal[:,0]),grade(legal.all(1))
    return {k:dict(nominal=nominal[i], paired=paired[i], hits=int(hits[:,0,i].sum()),
                   changed=int((change[:,i]>1.e-10).sum())) for i,k in enumerate(ROLES)}


def report():
    path = ROOT/'native.json'
    d = read(path)
    assert d['code'] == digest(Path(study.__file__)) and d['roles'] == list(ROLES)
    assert all(digest(f)==v for f,v in d['pins'].items())
    rows = d['rows']
    assert len(set(r['prefix'] for r in rows)) == len(rows) == 20
    groups = dict(all=rows, fast=[r for r in rows if r['fast']])
    for panel in ('tt2280','tt2290'):
        groups[panel] = [r for r in rows if r['panel']==panel]
        assert len(groups[panel])==10
    scores = {k:stats(v) for k,v in groups.items()}
    total = scores['all']
    def improvement(k):
        return (total[k]['nominal']['count'] >= total['original']['nominal']['count']+3 and
                total[k]['paired']['count'] >= total['original']['paired']['count']+2 and
                all(scores[p][k]['paired']['count'] >= scores[p]['original']['paired']['count']
                    for p in ('tt2280','tt2290')))
    advance = improvement('carry') and all(total['carry']['paired']['count']>total[k]['paired']['count']
                                              for k in ('cold','drag','wrong'))
    return dict(source=digest(path),panels=scores,advance=advance,hindsight_gain=improvement('hindsight'),
                n={k:len(v) for k,v in groups.items()})


if __name__=='__main__':
    results = report()
    (ROOT/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print(results['advance'],results['hindsight_gain'],results['n'])
    for k,v in results['panels']['all'].items():
        print(k,v)
