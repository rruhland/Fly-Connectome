from pathlib import Path
import numpy as np
from scripts.experimental import tt811_audit as A, tt812_timing_credit as C
from scripts.experimental import tt813_bounce_transfer as B, tt814_rebound_games as R
from scripts.experimental import tt815_actual_workspace as W, tt816_flight_history as F
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_prospective_real_games_and_memory():
    root = A.J.ROOT
    s = _read(root/'summary.json')
    assert s['protocol']==_hash(A.J.PLAN) and s['audit']==_hash(Path(A.__file__))
    assert not s['panel_pass'] and s['opponent_target'] and not s['acceleration']
    a = s['results']['carry']
    assert (a['total'],a['median'],a['zeros'],a['ge30'])==(459,15.5,2,5)
    assert sum(a['replies']['answers'])==458 and a['counts']['live']==24
    assert a['start']==[72,2623] and a['end']==[96,3082]
    assert s['comparisons']['locked']['changes']==[]
    for k,v in s['results'].items():
        assert v['files']==[_hash(root/f'{k}-{i:02}.json.gz') for i in range(24)]


def test_cold_streak_across_restart_does_not_replace_enrollment():
    root = A.J.ROOT
    v = _read(root/'cold-witness'/'verified.json')
    assert not v['primary'] and v['role']=='cold'
    assert v['points']==[250,55] and v['returns']==305 and v['replies']==304
    assert v['samples']==235204 and min(v['nearest'],v['terminal'])>0.
    assert all(_hash(Path(k))==h for k,h in v['pins'].items())
    g = _read(root/'cold-00.json.gz')
    assert g['points'][1]['opening_count']==250
    assert g['end']==_read(root/'cold-01.json.gz')['start']


def test_one_sided_credits():
    s = _read(C.ROOT/'summary.json')
    assert s['stable'] and s['benefit'] and not s['play']
    for k in C.ROLES:
        assert not s['comparisons'][k]['changes']
        assert s['timing'][k]['tail']>s['timing']['carry']['tail']
    assert s['results']['positive']['end']==[0,3082]
    assert s['results']['negative']['end']==[96,0]


def test_bounce_forecast_and_native_gate():
    x = [.1,-1.,.83,.25,-3.6,-2.]
    assert B.descending(x) and not B.descending(None)
    assert not B.descending(x[:5]+[.4])
    y = B.Bounce().predict(x)
    assert y[0]>0 and y[2]>.78
    b = _read(B.ROOT/'summary.json')
    assert b['physical'] and not b['carry'] and B.stats(b['rows'])==b['pooled']
    s = _read(R.ROOT/'summary.json')
    assert not s['advance'] and s['pooled']['saves']==2
    assert all(_hash(R.path(c))==r['digest'] for c,r in zip(_read(R.PLAN)['cases'],s['rows'],strict=True))


def test_touch_and_predicted_range_accounting():
    s = _read(W.ROOT/'summary.json')
    grid = s['results']['aggregate']['grid']
    assert grid['all_offers']==3374 and grid['unknown']==7
    assert grid['support']==67 and grid['at_least_one_return']==30
    assert sum(x['paid'] for x in grid['cells'])==3278
    assert s['results']['mixed']['contacts']['z']['legal'][-1]==5
    assert s['assignment']['TT811']['lateral']['reached']==0
    d = _read(F.ROOT/'summary.json')
    assert not d['advance'] and d['digest']==_hash(F.ROOT/'rows.json.gz')
    rows = _read(F.ROOT/'rows.json.gz')
    assert F.stats([r for r in rows if r['panel']!='TT775'])==d['held']


def test_depth_recursive_update_matches_weighted_ridge():
    r = F.Readout()
    data = np.array([[1.,2.],[1.,-3.],[1.,.5]])
    y = np.array([.1,-.1,.3])
    weights = np.array([1.,4.,1.])
    for x,t,w in zip(data,y,weights,strict=True):
        r.learn(x,t-r.estimate(x),w==1.)
    np.testing.assert_allclose(r.w,np.linalg.solve(np.diag([2.,24.])+data.T@(weights[:,None]*data),data.T@(y*weights)))
