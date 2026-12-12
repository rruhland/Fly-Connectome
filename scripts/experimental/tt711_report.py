"""Score native optical interventions using exact same-receipt pairs."""
from pathlib import Path
import sys

import numpy as np
from . import tt711_optical_reach as T
from .tt4_transfer_trial import _read,_write,_hash


def collect():
    data = []
    files = {}
    cpu,n = 0.,0
    for jobs in T.check()['jobs']:
        for c in jobs:
            f = T.path(c)
            files[f.name] = _hash(f)
            v = _read(f)
            assert v['protocol']==_hash(T.PLAN) and v['source']==c
            assert [r['leg'] for r in v['rows']]==c['legs']
            for row in v['rows']:
                a = row['results']
                assert len(a)==len(T.ROLES) and a[0]['replayed']
                assert all(r['replayed'] for r in a if r['legal']!=a[0]['legal'])
                data.append(dict(parent=c['parent'],**row))
            n += v['ticks']
            cpu += v['cpu']
    assert len(data)==len(set(r['arrival'] for r in data))
    return data,dict(files=files,cpu=cpu,prefix_ticks=n,
                     reissued=sum(v['replayed'] for r in data for v in r['results']))


def stats(ok,first):
    win = ok & ~ok[:,:1]
    loss = ~ok & ok[:,:1]
    any_win = win.any(axis=1)
    return dict(legal=ok.sum(0).tolist(),saves=win.sum(0).tolist(),losses=loss.sum(0).tolist(),
                first_saves=win[first].sum(0).tolist(),first_losses=loss[first].sum(0).tolist(),
                union=int(any_win.sum()),union_first=int(any_win[first].sum()),
                unrecovered=int((~ok.any(1)).sum()),wins_per_miss=ok[~ok[:,0]].sum(1).tolist())


def report():
    data,meta = collect()
    ok = np.array([[v['legal'] for v in r['results']] for r in data])
    first = np.array([r['first'] for r in data])
    z = stats(ok,first)
    assert ok.shape==(32,9) and z['legal'][0]==18 and first.sum()==4 and ok[first,0].sum()==1
    a,b,c = z['legal'][:3]
    directed = b>=a+4 and z['losses'][1]<=2 and b>c
    capacity = z['union']>=10 and z['union_first']>=2
    out = dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),roles=T.ROLES,stats=z,
               directed=directed,capacity=capacity,**meta)
    print({k:v for k,v in out.items() if k!='files'})
    _write(T.ROOT/'summary.json',out)


if __name__=='__main__':
    report()
