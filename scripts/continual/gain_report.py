"""CL021. Select a single action correction on rehearsal only."""
from pathlib import Path
import json
import numpy as np
from . import gain_control as g
from .early_recovery import digest
from .response_screen import read


def choose(won, errors):
    assert len(won) == len(errors) == 25
    kept = won & won[:,0,None]
    return int(np.lexsort((np.arange(won.shape[1]), errors.mean(0),
                           -kept.sum(0), -won.sum(0)))[0])


def summary(y, error, idx):
    orig = y[:,0,0]
    def body(j):
        a = y[:,j]
        selected = a[:,idx]
        return dict(total=a.sum(0).tolist(), any=int(a.any(1).sum()), off=int(a[:,0].sum()),
                    on=int(selected.sum()), gain=int(selected.sum()-a[:,0].sum()),
                    saved=int((selected & ~a[:,0]).sum()), displaced=int((~selected & a[:,0]).sum()),
                    preserved=int((selected & orig).sum()), untouched_preserved=int((a[:,0]&orig).sum()),
                    error=error[:,j].mean(0).tolist())
    return dict(n=len(orig),nominal=body(0),reduced=body(1))


def report():
    path = g.ROOT/'native.json'
    data = read(path)
    assert data['code'] == digest(Path(g.__file__)) and data['protocol']==digest(g.PLAN)
    assert data['source']==digest(g.source.ROOT/'cases.json')
    assert data['options']==g.OPTIONS.tolist() and data['bodies']==list(g.BODIES)
    cases,original,_,_ = g.source.load()
    rows = data['rows']
    for case,r in zip(cases,rows,strict=True):
        assert all(case[k]==r[k] for k in ('prefix','panel','launch','leg'))
    def matrix(key):
        return np.array([[b[key] for b in r['bodies']] for r in rows])
    wins,errors = matrix('won'),matrix('mae_mrad')
    assert wins.shape == errors.shape == (61,2,10)
    np.testing.assert_array_equal(wins[:,0,0],original[:,0])
    assert not errors[:,0,0].any() and matrix('max_error').max() < 1.e-9
    k = choose(wins[:25,1],errors[:25,1])
    panels = np.array([r['panel'] for r in rows])
    assert list(panels)==['tt2260']*25+['tt2280']*18+['tt2290']*18
    groups = {p:panels==p for p in g.source.PANELS}
    groups['held'] = panels!='tt2260'
    groups['fast'] = groups['held'] & np.array([r['fast'] for r in rows])
    scores = {p:summary(wins[ix],errors[ix],k) for p,ix in groups.items()}
    h = scores['held']
    advance = (h['nominal']['off']-h['reduced']['off']>=3 and h['reduced']['gain']>=3
               and h['nominal']['gain']<0 and
               all(scores[p]['reduced']['gain']>0 for p in ('tt2280','tt2290')))
    return dict(source=digest(path),choice=k,selected=g.OPTIONS[k].tolist(),scores=scores,
                commands=int(matrix('commands').sum()),max_error=float(matrix('max_error').max()),
                advance=advance)


if __name__ == '__main__':
    result = report()
    (g.ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['choice'], result['advance'], result['commands'])
    for key,v in result['scores'].items():
        print(key,v['n'],v['nominal']['total'],v['reduced']['total'],v['reduced']['any'])
