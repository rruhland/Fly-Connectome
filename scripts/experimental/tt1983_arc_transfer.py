"""Test complementary arc coverage and feedback on disjoint launches."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1982_arc_library as R
from .tt4_transfer_trial import _hash,_read,_write

S,N = R.H.L.S,R.W.N
ROOT = Path('artifacts/tt1983_arc_transfer')


def library():
    arc = np.zeros((220,64),bool)
    for slot in range(3):
        f = R.ROOT/f'part-{slot}.npz'
        meta = _read(f.with_suffix('.json'))
        assert meta['plan']==_hash(R.PLAN) and meta['data']==_hash(f)
        with np.load(f) as d:
            arc[slot::3] = d['legal']
    return arc


def select(old,arc,count=6):
    used = []
    covered = old.any(1)
    for _ in range(count):
        merit = (arc[~covered].sum(0)*(len(old)+1)+arc[~old[:,0]].sum(0))*(len(old)+1)+arc.sum(0)
        merit[used] = -1
        i = int(merit.argmax())
        used.append(i)
        covered |= arc[:,i]
    return used


def coverage(old,arc):
    gap = ~old.any(1)
    return dict(n=len(old),faults=int((~old[:,0]).sum()),gaps=int(gap.sum()),
        extra=int(arc[gap].any(1).sum()),solved=int((~old[:,0]&arc.any(1)).sum()),
        hits=arc.sum(0).tolist())


def report():
    rows,x,y = R.previous()
    arc = library()
    paths = [Path(__file__),R.PLAN]
    paths += [R.ROOT/f'part-{i}.{k}' for k in ('npz','json') for i in range(3)]
    choices = select(y[:N],arc[:N])
    groups = dict(prior=[],random=list(range(6)),learned=choices,full=list(range(64)))
    out = {}
    for name,indices in groups.items():
        a = arc[:,indices]
        pool = np.hstack([y,a])
        result = dict(indices=indices)
        for mode,sl in [('train',slice(N)),('held',slice(N,None)),('last',slice(188,None))]:
            result[mode] = coverage(y[sl],a[sl])
        if name!='full':
            result['control'] = {m:S.evaluate(x,pool,m,N) for m in S.MODES}
        out[name] = result
    c = out['learned']['control']
    w = c['online']
    extra = out['learned']['held']['extra']
    passed = (extra>=max(3,out['random']['held']['extra']+2)
              and w['paid']>=out['prior']['control']['online']['paid']+2
              and w['paid']>=c['frozen']['paid'] and w['lost']<=1
              and w['paid']>max(c['shuffled']['paid'],c['cold']['paid']))
    return dict(pins=R.W.T.G.B.A.pins(paths),passed=passed,results=out)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    for k,v in s['results'].items():
        print(k,[v[j]['extra'] for j in ('train','held','last')],v['indices'][:6])
        for m,a in v.get('control',{}).items():
            print(m,*[a[j] for j in ('paid','saved','lost','ranked','available')])
