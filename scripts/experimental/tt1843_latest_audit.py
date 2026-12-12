"""Compare one-flight memory with the leaky integral at matched releases."""
from pathlib import Path
from statistics import mean

from . import tt1841_drift_audit as A
from . import tt1842_latest_flight as X
from .tt4_transfer_trial import _hash,_read,_write


def analyze():
    p = _read(X.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert p['jobs']==[list(row) for row in X.JOBS]
    assert p['physics']==X.L.check()['physics']
    primary = X.L.ROOT/'summary.json'
    base = _read(primary)
    assert base['audit']==_hash(Path(A.__file__))
    rows = []
    for seed,key in X.JOBS:
        latest,r = A.sample(p,seed,key,'latest',cohort=X,cls=X.Latest)
        orig = next(v for v in base['rows'] if v['seed']==seed)
        path = X.L.ROOT/f'{seed}-drift.json.gz'
        assert orig['drift']['source']==_hash(path)
        drift = _read(path)
        assert latest['trial']['events'][:3]==drift['trial']['events'][:3]
        assert r['updates'][0]==orig['drift']['updates'][0]
        diff = next((i for i,(u,v) in enumerate(zip(drift['trial']['actions'],
                           latest['trial']['actions'])) if u!=v),None)
        n = min(len(latest['history']),len(drift['history'])) if diff is None else diff+1
        assert latest['history'][:n]==drift['history'][:n]
        if diff is not None:
            assert r['updates'][1]['tick']<diff
        common = min(orig['drift']['count'],r['count'])
        depth = {k:mean(abs(v-base['desired_offset_mm']) for v in a['impact_y_mm'][1:common])
                 for k,a in [('drift',orig['drift']),('latest',r)]}
        rows.append(dict(seed=seed,profile=key,latest=r,first_difference=diff,
                         shared_credits=common,depth_mae_mm=depth,
                         frozen_count=orig['span_free']['count'],drift_count=orig['drift']['count']))
    return dict(protocol=_hash(X.PLAN),primary=_hash(primary),audit=_hash(Path(__file__)),
                rows=rows,latest_ten=sum(row['latest']['count']>=10 for row in rows))


if __name__=='__main__':
    out = analyze()
    _write(X.ROOT/'summary.json',out)
    for row in out['rows']:
        print(row['seed'],row['profile'],row['latest']['count'],row['latest']['reason'],
              row['latest']['collider'],row['latest']['ticks'])
