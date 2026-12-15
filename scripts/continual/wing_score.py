"""CL063. Conditional and full historical coverage of the lateral drive."""
from pathlib import Path
import numpy as np
from . import wing_drive as w
from .live_score import _read,_write,digest


def report():
    meta = _read(w.ROOT/'checks.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    rows = _read(w.base.ROOT/'cases.json')['rows']
    with np.load(w.DATA) as f:
        d = dict(f)
    ids = d['index']
    assert len(ids)==len(np.unique(ids))
    assert all(w.trigger(f) for f in d['forecast'])
    train = np.array([r['launch'] for r in rows])[None,:]!=d['launch'][:,None]
    train &= np.isin(np.arange(203),meta['teachers'])
    np.testing.assert_array_equal(train,d['train'])
    assert (train.sum(1)>0).all()
    hit = d['approach'][:,:,18]>0
    forward = hit&(d['departure'][:,:,3]>0)
    win = d['win']
    stable = d['stress'].all(2)
    assert not (stable&~win).any() and not (win&~forward).any()
    results = {}
    for label,k in [('rapid',ids<61),('other',(ids>=61)&(ids<203)),('stand',ids>=203)]:
        def counts(x):
            return x[k].sum(0).tolist()
        block = dict(ids=ids[k].tolist(),n=int(k.sum()),contact=counts(hit),forward=counts(forward),
                   legal=counts(win),stable=counts(stable),any_legal=int(win[k].any(1).sum()),
                   any_stable=int(stable[k].any(1).sum()))
        for key,z in [('legal',win),('stable',stable)]:
            block[key+'_gained'] = [ids[k&m&~z[:,0]].tolist() for m in z.T]
            block[key+'_lost'] = [ids[k&~m&z[:,0]].tolist() for m in z.T]
        results[label] = block
    rapid,other,stand = results.values()
    gain = rapid['stable'][1]-rapid['stable'][0]
    kept = other['stable'][0]-len(other['stable_lost'][1])
    extra = stand['stable'][1]-stand['stable'][0]
    better = sum(x['stable'][1]-x['stable'][-1] for x in results.values())>0
    return dict(roles=list(w.ROLES),panels=results,advance=gain>=3 and kept>=2 and extra>=1 and better,
                trials=int(win.size+2*win.sum()),cpu=meta['cpu'],teachers=len(meta['teachers']),
                pins={str(f):digest(f) for f in (w.ROOT/'checks.json',Path(__file__).resolve().relative_to(Path.cwd()))})


if __name__=='__main__':
    result = report()
    _write(w.ROOT/'results.json',result)
    print(result['advance'],result['trials'],result['cpu'],result['teachers'])
    for label,d in result['panels'].items():
        print(label,d['n'],d['contact'],d['forward'],d['legal'],d['stable'],d['any_legal'],d['any_stable'])
