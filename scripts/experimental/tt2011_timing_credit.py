"""Compare arms with identical eligibility and the same chosen-outcome memory."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2010_earlier_window as E
from .tt4_transfer_trial import _hash,_read,_write
R,W,S = E.R,E.W,E.H.L.S
ROOT = Path('artifacts/tt2011_timing_credit')


def load():
    rows,x,old = R.previous()
    data = [None]*len(rows)
    full = np.repeat(old[:,None,:],2,axis=1)
    q = x.copy()
    for slot in range(E.PARTS):
        f = E.ROOT/f'part-{slot}.npz'
        p = _read(f.with_suffix('.json'))
        assert p['plan']==_hash(E.PLAN) and p['data']==_hash(f)
        with np.load(f) as d:
            y = d['legal']
        for v in p['rows']:
            i = v['i']
            assert data[i] is None
            data[i] = v
            if v.get('match'):
                assert v['prefix']==rows[i]['prefix']
                full[i] = y[v['index']]
                q[i] = v['key']
    keep = np.array([bool(r.get('match')) for r in data])
    assert np.all(full[:,:,0]==old[:,:1])
    return rows,data,x,q,old,full,keep


def summary(rows,old,y,target):
    mask = target&~old[:,0]
    saved = y.any(1)&mask
    possible = old.any(1)&mask
    return dict(n=int(target.sum()),faults=int(mask.sum()),covered=int(saved.sum()),
        extra=int((saved&~possible).sum()),missing=int((possible&~saved).sum()),
        wins=y[target].sum(0).tolist(),added=[i for i in np.flatnonzero(saved&~possible).tolist()],
        displaced=np.flatnonzero(possible&~saved).tolist())


def report():
    rows,data,x,q,old,full,keep = load()
    dev = np.arange(len(old))<W.N
    paths = [Path(__file__),E.PLAN,Path(S.__file__)]
    paths += [E.ROOT/f'part-{i}.{k}' for k in ('npz','json') for i in range(E.PARTS)]
    out = {}
    for role,key,y in [('early',q,full[:,0]),('delayed',q,full[:,1]),('onset',x,old)]:
        group = {}
        for k,mask in [('dev',dev),('later',~dev)]:
            group[k] = summary(rows,old,y,keep&mask)
        group['control'] = {m:S.evaluate(key[keep],y[keep],m,int((keep&dev).sum())) for m in S.MODES}
        out[role] = group
    gaps = []
    for i in range(188,len(rows)):
        if rows[i]['launch'] in (12690,9572,15421,15404,10591) and not old[i,0]:
            gaps.append(dict(launch=rows[i]['launch'],i=i,offset=data[i]['offset'],
                match=data[i].get('match'),early=np.flatnonzero(full[i,0]).tolist(),
                delayed=np.flatnonzero(full[i,1]).tolist()))
    a,b,c = [v['later']['covered'] for v in out.values()]
    return dict(pins=W.T.G.B.A.pins(paths),errors=[r['i'] for r in data if r.get('match')==False],
        absent=[r['i'] for r in data if not r['offset']],gaps=gaps,results=out,
        timing_pass=a>=b+3 and a>=c+2)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['gaps'],s['absent'],s['errors'])
    for k,v in s['results'].items():
        print(k,v['dev']['covered'],v['later'],{m:r['paid'] for m,r in v['control'].items()})
