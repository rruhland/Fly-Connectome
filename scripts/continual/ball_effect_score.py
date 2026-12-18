"""Audit first rises, common initial conditions and sustained memory comparisons."""
from pathlib import Path
from hashlib import sha256
import json
import gzip
import numpy as np
from . import ball_effect_trials as pairs,direct_drop as full


def load(path):
    with gzip.open(path) as f:
        d = json.load(f)
    for p,h in d['pins'].items():
        assert sha256(Path(p).read_bytes()).hexdigest()==h,p
    return d


def measure(record):
    e = record['tape']['events']
    v = record['stats']
    n = 0 if v['invalid'] else pairs.design.consecutive(e)
    assert v['credited']==n
    rise = next(x['rise'] for x in e if x['kind']=='bounce' and x['index']==1) if n else 0.
    q = np.array([r[1] for r in record['history']])
    return n,rise,np.max(np.abs(np.rad2deg(np.diff(q,axis=0)*60)),axis=0)


def report():
    total = 0
    results = {}
    for i in range(8):
        a,b = (load(pairs.ROOT/f'pair-{i+k}.json.gz') for k in (0,8))
        assert a['case']==b['case'] and a['profile_sha256']==b['profile_sha256']
        assert a['effects']==b['effects']
        total += a['cpu']+b['cpu']
        rows = [d['records'][r] for d in (a,b) for r in ('9','21')]+[b['records']['0']]
        start = min(v['stats']['first_action'] for v in rows[:4])
        assert all([r[:2] for r in v['history'][:start+1]]==
                   [r[:2] for r in rows[0]['history'][:start+1]] for v in rows)
        heights = [measure(v)[1] for v in rows]
        assert heights==[v['actual'] for v in rows]
        for j,role in enumerate(('paired','shuffled','hold')):
            lo,hi = heights[2*j],heights[min(4,2*j+1)]
            results.setdefault(role,[]).append(dict(lo=lo,hi=hi,
                passed=bool(lo and hi-lo>=.04),error=(abs(lo-.09)+abs(hi-.21))/2))
    for role,rows in results.items():
        print(role,sum(r['passed'] for r in rows),np.mean([r['error'] for r in rows]),
              np.round([[r['lo']*100,r['hi']*100] for r in rows],1).tolist())
    print('pairs cpu',round(total,2))
    if not (full.ROOT/'assisted-1.json.gz').exists():
        return
    total = 0
    for i in range(2):
        start = None
        for role in full.ROLES:
            d = load(full.ROOT/f'{role}-{i}.json.gz')
            total += d['cpu']
            assert d['role']==role
            r = d['record']
            prefix = [d['case'],d['profile_sha256'],r['history'][0][:2]]
            if start is None:
                start = prefix
            assert prefix==start
            v = r['stats']
            n,rise,speed = measure(r)
            print(i,role,n,round(rise*100,1),v['invalid'],v['censored'],np.round(speed,1),
                  round(v['policy_p99_ms'],2),v['late'])
    print('sustained cpu',round(total,2))


if __name__=='__main__':
    report()
