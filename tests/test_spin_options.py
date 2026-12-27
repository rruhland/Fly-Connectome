"""Mechanical feasibility, conditioning, active camera reissues."""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import spin_options as grid, paired_spin_drive as drive
from scripts.continual import paired_spin_drive_screen as screen
from scripts.continual import learned_lift_capacity as lift, transfer_impulses as teach
from scripts.continual import ready_from_table as ready
from scripts.continual import ready_position_trial_score as score


def fetch(path):
    data = json.loads(gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes())
    assert data['pins']==grid.src.pins(list(map(Path,data['pins'])))
    return data


def test_value_of_later_information():
    x = np.array([[[1,0],[0,2]],[[0,2],[0,0]]])
    v = grid.maxima(x)
    assert v['common']==(2,0)
    assert v['split']==(3,1)
    assert v['independent']==(4,2)


def test_distinct_continuations_and_order():
    d = fetch(grid.ROOT/'results.json.gz')
    for s in d['rows']:
        if s['start'] is None:
            continue
        n = np.array(s['counts'])
        assert (n[:,:,0]>=n[:,:,1]).all()
        for idx in s['distinct']:
            assert idx==sorted(set(idx)) and idx[0]==0
        v = grid.maxima(n[:,:,0].min(1))
        for j in range(2):
            for k in ('same_late','common'):
                assert v['original'][j]<=v[k][j]<=v['split'][j]<=v['independent'][j]
    assert grid.summary(d['rows'],45,True)==d['stats']['45floor']


def test_early_decision_independent_of_unobserved_future():
    e = next(grid.film.histories([],'shared'))[0]
    whole = drive.design(e)
    for i in range(1,len(whole)):
        early = drive.design(dict(e,frames=e['frames'][:i]))
        np.testing.assert_array_equal(early,whole[:i])
    i,_ = grid.fit.evidence(e['frames'])
    assert whole[:i,0].all() and not whole[:i,1:].any()


def test_practice_and_replay():
    for mode in drive.MODES:
        d = fetch(drive.ROOT/f'{mode}.json')
        assert np.min(np.diff([r['value'] for r in d['trace']]))>=-1.e-10
    d = fetch(drive.ROOT/'screen.json.gz')
    assert screen.summary(sum(d['rows'].values(),[]))==d['stats']['total']
    assert fetch(screen.movies.CACHE)['rows'][0]['seed']==169301


def test_learned_velocity_matches_encoded_increments_without_flex():
    n = 8
    w = np.random.default_rng(1700).normal(size=(3,8))
    # First response tap only. Directly convolve measured increments.
    u = np.random.default_rng(1).normal(size=(3,n))
    du = u-np.roll(u,1,axis=1)
    dq = sum(w[:,k,None]*np.roll(du,k,axis=1) for k in range(8))
    expected = 30*grid.run.STEP*lift.shape.LEVER@dq/1000
    np.testing.assert_allclose(lift.predict(w,n)@u.ravel(),lift.transfer(n)@expected,atol=1.e-12)


def test_steady_limit_and_selection():
    d = fetch(lift.ROOT/'results.json')
    for group in d['data']:
        for mode,s in group['selected'].items():
            assert lift.select(group['rows'],mode)==s
            assert s['stress']<=s['quiet']
        optimum = group['selected']['informed']['best']
        for k in lift.TIGHT:
            assert group['selected'][k]['best']<=optimum+1.e-7
        for row in group['rows']:
            q = np.tile(row['pitch'],(1,2))
            assert abs(q).max()<=34+1.e-6 and abs(np.diff(q)).max()<=8+1.e-6
            assert abs(np.diff(q,n=2)).max()<=4+1.e-6


def test_table_sufficient_statistics_equal_sequential_updates():
    rng = np.random.default_rng(1702)
    du = rng.integers(-3,4,(19,3))
    q = rng.integers(-5,6,(20,3))
    prior = grid.run.start(1)[0]
    state = teach.learn(prior,[('a',du,q)])
    w,P = prior[:24].copy(),prior[24:].copy().reshape(24,24)
    x,y = teach.regressor(du,q)
    for v,b in zip(x.reshape(-1,24),y.ravel(),strict=True):
        k = P@v
        den = 1.+k@v
        w += k*(b-w@v)/den
        P -= np.outer(k,k)/den
    np.testing.assert_allclose(state,np.r_[w,P.ravel()],atol=1.e-10)


def test_table_recount_and_snapshot():
    d = fetch(teach.ROOT/'results.json.gz')
    assert teach.aggregate(d['histories'])==d['stats']
    for h in d['histories']:
        assert h['before'][4]==h['after'][4]
        assert h['rows'][0]['pitch'][1]==h['rows'][0]['pitch'][5]
        assert len(set(v['n'] for v in h['lift']['matched']))==1
    for hist in screen.movies.histories([]):
        for e in hist:
            assert not grid.fit.baseline(e)[:,9::11].any()


def test_silent_preparation_and_axis_independence():
    w,C = score.sim.learned()
    x = np.zeros((12,3))
    q = x.copy()
    q[4:,0] = 2
    np.testing.assert_array_equal(ready.condition(x,q,w,C),w)
    x[1:,0] = 3
    updated = ready.condition(x,q,w,C)
    assert not np.array_equal(updated,w)
    np.testing.assert_array_equal(updated[1:],w[1:])
    np.testing.assert_allclose(ready.condition(x+4,q-3,w,C),updated)


def test_ready_recount():
    d = fetch(ready.ROOT/'results.json.gz')
    for k,blocks in d['data'].items():
        assert screen.summary([r for b in blocks for r in b['rows']],ready.MODES)==d['stats'][k]
        for b in blocks:
            assert b['before'][5]==b['after'][5]
            assert b['rows'][0]['pitch'][1]==b['rows'][0]['pitch'][6]


@pytest.mark.parametrize('g',range(4))
def test_active_camera_trial(g):
    d = fetch(score.ROOT/f'check-{g}.json')
    for mode in score.MODES:
        rows = score.read(score.sim.path(g,mode))
        assert len(rows)==7 and d['proof'][mode]['reissued']==525
        for r,b in zip(rows,d['rows'],strict=True):
            assert r['seed']==b['seed'] and b[mode]['hits']==score.count(r,45)
            assert b[mode]['high']==score.count(r,50)
            if r['offer']==8:
                assert not any(t['started'] for t in r['trace'])
            if r['offer']==0:
                assert b['ready']['hits']==b['reset']['hits']
