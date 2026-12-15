"""CL118. Separate effects on one pair, retrieval and opportunity."""
from pathlib import Path
import numpy as np
from .swing_path import ROOT,DATA,_read,_write,digest


def compare(a,b,ids):
    return dict(original=int(a.sum()),path=int(b.sum()),gained=ids[b&~a].tolist(),
                displaced=ids[a&~b].tolist(),kept=int((a&b).sum()))


def changes(old,new,ids,nearest):
    a,b = old[:,1:],new[:,2:]
    i = np.arange(len(ids))
    assert np.array_equal(old[:,0],new[:,0]) and np.array_equal(a[i,nearest],new[:,1])
    available = old.any(1)
    return dict(pairs=compare(a,b,np.broadcast_to(ids[:,None],a.shape)),
                direct=int(old[:,0].sum()),nearest=compare(new[:,1],b[i,nearest],ids),
                donors=compare(a.any(1),b.any(1),ids),
                fallback=compare(available,b.any(1)|old[:,0],ids),
                combined=compare(available,b.any(1)|available,ids))


def report():
    meta = ROOT/'checks.json'
    info = _read(meta)
    assert all(digest(k)==h for k,h in info['pins'].items())
    with np.load(DATA) as f:
        d = dict(f)
    old,new = d['base'],d['survived']
    tests = dict(hit=(d['baseline_hit'],d['approach'][:,:,18]==1),
                 nominal=(old[:,:,4],new[:,:,4]),
                 endpoints=(old[:,:,[0,4,8]].all(2),new[:,:,[0,4,8]].all(2)),
                 reliable=(old.all(2),new.all(2)))
    scores = {}
    for name,m in [('both',d['panel']>=0),('cl048',d['panel']==0),('cl064',d['panel']==1)]:
        scores[name] = {k:changes(a[m],b[m],d['index'][m],d['nearest'][m]) for k,(a,b) in tests.items()}
    def extra(k):
        return len(scores[k]['reliable']['combined']['gained'])
    def nearest(k):
        v = scores['both'][k]['nearest']
        return v['path']-v['original']
    union = extra('both')>=3 and extra('cl048')>0 and extra('cl064')>0
    nearest_ok = nearest('reliable')>=2 and nearest('nominal')>=0
    return dict(advance=union or nearest_ok,union=union,nearest=nearest_ok,cpu=info['cpu'],
                groups=scores,changed=int((d['difference']>1.e-8).sum()),calls=int(d['tested'].sum()),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in (meta,Path(__file__))})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k not in ('groups','pins')})
    for k,g in d['groups']['both'].items():
        print(k,g['nearest'],g['fallback'],g['pairs']['original'],g['pairs']['path'])
