"""Separate choice, gate and coverage for the new rising-stroke actions."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2036_lift_transfer as H
from .tt4_transfer_trial import _hash,_read,_write
ROOT = Path('artifacts/tt2038_lift_ranks')


def report():
    rows,x,old,new,bank = H.load()
    s = H.report()
    n = H.W.N
    y = np.hstack([old,new])
    actor = H.S.Credit(x[:n],y[:n],'online')
    details = []
    for i,(q,v) in enumerate(zip(x[n:],y[n:],strict=True),n):
        a,k = actor.choose(q)
        assert a==s['results']['online']['actions'][i-n]
        ranking = np.argsort(-actor.predict(q)[1:],kind='stable')+1
        assert ranking[0]==k
        hit = np.flatnonzero(v[ranking])
        details.append(dict(i=i,launch=rows[i]['launch'],leg=rows[i]['leg'],chosen=a,
            win=bool(v[a]),prior=bool(v[0]),rank=int(hit[0])+1 if len(hit) else None,
            available=np.flatnonzero(v).tolist()))
        actor.feedback(q,a,v[a])
    failures = [r for r in details if not r['prior']]
    ranks = {str(k):sum(r['rank'] is not None and r['rank']<=k for r in failures)
             for k in (1,3,5,10,20,len(y[0])-1)}
    groups = {}
    for name in ('prior','learned'):
        selected = new[:,[v['kind']==name for v in bank]]
        pool = np.hstack([old,selected])
        a = H.S.evaluate(x,pool,'online',n)
        groups[name] = dict(size=selected.shape[1],extra=int((~old[n:].any(1)&selected[n:].any(1)).sum()),
                            **{k:a[k] for k in ('paid','saved','lost','ranked')})
    return dict(pins=H.W.T.G.B.A.pins([Path(__file__),H.PLAN,H.ROOT/'summary.json']),
        ranks=ranks,groups=groups,rows=details,
        blocked=sum(r['rank']==1 and r['chosen']==0 for r in failures),
        wrong=sum(bool(r['rank']) and r['rank']>1 for r in failures))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['ranks'],s['groups'],s['blocked'],s['wrong'])
