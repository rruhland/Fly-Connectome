"""How quickly does an earlier library of trial outcomes identify a useful action?"""
from math import comb
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1943_active_practice as M
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1944_practice_audit')
BUDGETS = (1,4,8,16)


def practice(x,y,q,observe,mode):
    # Distance in TT1930 standardized camera and joint coordinates. The
    # neighborhood width follows the 10th neighbor on the previous roster.
    d = np.sum((x-q)**2,axis=1)
    w = np.exp(-d/max(1.,np.sort(d)[9]))
    if mode=='shuffled':
        w = np.random.default_rng(19441212).permutation(w)
    elif mode=='global':
        w = np.ones_like(w)
    tried = []
    for _ in range(max(BUDGETS)):
        scores = w@y
        scores[tried] = -1.
        k = int(scores.argmax())
        tried.append(k)
        if observe(k):
            return dict(tried=tried,first=len(tried))
        if mode!='frozen':
            w *= np.where(y[:,k],.1,1.)
    return dict(tried=tried,first=None)


def chance(n,w,b):
    return 1.-comb(n-w,b)/comb(n,b)


def report():
    index = M.ROOT/'index.json'
    meta = _read(index)
    assert meta['protocol']==_hash(M.PLAN) and meta['data']==_hash(M.DATA)
    with np.load(M.SOURCE) as d:
        x,y = d['keys'],d['legal'][:,1:].astype(float)
    with np.load(M.DATA) as d:
        keys,paid = d['keys'],d['legal'].astype(bool)
    assert y.shape==(85,129) and paid.shape==(26,130)
    rows = []
    for r,q,awards in zip(meta['rows'],keys,paid,strict=True):
        actual = awards[1:]
        acts = {k:practice(x,y,q,actual.__getitem__,k) for k in M.ROLES[:-1]}
        rows.append(dict(prefix=r['prefix'],launch=r['launch'],leg=r['leg'],prior=bool(awards[0]),
                         count=int(actual.sum()),acts=acts))
    def grade(data):
        def score(k,b):
            if k=='random':
                return sum(chance(y.shape[1],r['count'],b) for r in data)
            return sum((r['acts'][k]['first'] or 99)<=b for r in data)
        return {str(b):{k:score(k,b) for k in M.ROLES} for b in BUDGETS}
    failures = [r for r in rows if not r['prior']]
    assert len(failures)==11
    f = grade(failures)
    a = f['8']
    possible = sum(r['count']>0 for r in failures)
    advance = (a['adaptive']>=a['frozen']+2 and a['adaptive']>max(
            a['random'],a['global'],a['shuffled']) and possible>=7)
    return dict(pins=M.B.A.pins([Path(__file__),M.PLAN,index,M.DATA,M.SOURCE]),
                original_faults=f,all=grade(rows),possible=possible,advance=advance,rows=rows)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['original_faults'],s['all'],s['possible'],s['advance'])
