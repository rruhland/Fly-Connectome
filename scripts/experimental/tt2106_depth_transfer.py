"""How much information does the bank lose to retrieval versus coverage?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2105_individual_drill as P
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2106_depth_transfer')


def choose(x,idx,paid,cost):
    n = len(paid)
    assert n==31 and cost.shape==paid.shape==(n,1+len(idx))
    q = x[n:]
    proximity = P.L.kernel(q,x[:n])
    nearest = proximity[:,idx].argmax(1)+1
    rank = cost.argsort(kind='stable').argsort(kind='stable')
    def reg(y):
        center = y.mean(0)
        coef = np.linalg.solve(P.L.kernel(x[:n],x[:n])+.35*np.eye(n),y-center)
        return (center+proximity@coef).argmax(1)
    return dict(zero=np.zeros(len(q),int),nearest=nearest,
        fixed=np.full(len(q),paid.sum(0).argmax()),award=reg(paid.astype(float)),
        rank=reg(-rank.astype(float)),direct=np.full(len(q),paid.shape[1]))


def report():
    lessons = P.lessons()
    paths = [P.DATA,P.PLAN,P.ROOT/'paired.json',Path(P.__file__),Path(__file__)]
    paths.extend(P.ROOT/f'part-{k}.json' for k in range(3))
    assert _read(P.ROOT/'paired.json')==dict(data=_hash(P.DATA),plan=_hash(P.PLAN))
    with np.load(P.DATA) as d:
        x,idx = d['x'],d['idx']
        y = d['records'][:,0].astype(bool)
        c = d['records'][:,1,0]
        np.testing.assert_array_equal(idx,np.flatnonzero([r['paid'] for r in lessons]))
        np.testing.assert_array_equal(d['z'],[lessons[j]['z'] for j in idx])
        assert y[idx,0,1+np.arange(len(idx))].all()
        n = len(lessons)
        order = choose(x,idx,y[:n,0,:-1],c[:n,:-1])
        held = y[n:]
        assert len(held)==18
        rows = {}
        for k,pick in order.items():
            wins = held[np.arange(len(pick)),:,pick]
            rows[k] = dict(actions=pick.tolist(),fourth=int(wins[:-6,0].sum()),later=int(wins[-6:,0].sum()),
                total=int(wins[:,0].sum()),stable=int(wins.all(1).sum()))
        options = y[:,:,:-1].copy()
        options[idx,:,1+np.arange(len(idx))] = False
        def coverage(block):
            return dict(n=len(block),nominal=int(block[:,0].any(1).sum()),
                stable=int(block.all(1).any(1).sum()),phase=int(block.any((1,2)).sum()),
                best=int(block[:,0].sum(0).max()))
        coverage_stats = dict(other=coverage(options[:n]),fourth=coverage(options[n:-6]),
            later=coverage(options[-6:]),combined=coverage(options[n:]))
    passed = [k for k,v in rows.items() if v['fourth']>=3 and v['later']>=2 and v['stable']>=2]
    return dict(pins=P.W.T.G.B.A.pins(paths),solutions=len(idx),rules=rows,coverage=coverage_stats,passed=passed)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['solutions'],s['coverage'],s['passed'])
    for k,v in s['rules'].items():
        print(k,v['fourth'],v['later'],v['stable'])
