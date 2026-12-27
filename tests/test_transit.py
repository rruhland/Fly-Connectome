"""Check command bounds and the CL1791 phase-specific speeds."""
import json
import sys

import numpy as np
import pytest

sys.setrecursionlimit(max(6500,sys.getrecursionlimit()))
from scripts.continual import transit,transit_score as score


@pytest.fixture(scope='module')
def run():
    return score.source.read(score.OUT)


def test_ordinary_movement_matches_cl907():
    rng = np.random.default_rng(1791)
    cap = np.linspace(.02,.05,5)
    z = rng.uniform(-.6,.6,(6,12))
    limits = np.array([[.086]*5,[-1.62]*5,[1.67]*5])
    old = transit.fit.rates(z,np.zeros(5),cap,27.,limits)
    np.testing.assert_allclose(transit.movement(z,np.zeros(5),cap,27.,limits,0),old,rtol=0.,atol=0.)


def test_no_acceleration_authority_at_impact(run):
    rows = [r for r in run['rows'] if 'hit' in r]
    assert any(max(map(abs,r['details']['transit']['code'][:5]))>1.01 for r in rows)
    for r in rows:
        assert r['radius']>.055 and np.max(abs(np.asarray(r['rates'])))<=.8
        for k in transit.ROLES[1:]:
            d = r['details'][k]
            assert max(abs(np.array(d['speed'])/run['cap']))<=1.
            if k in ('usual','transit'):
                assert d['first']==r['lead']
                assert not np.any(r['rates'][transit.ROLES.index(k)][:d['first']])


def test_all_historical_baselines_recovered(run):
    prior = score.source.read(score.source.TEST)['rows']
    for r,p in zip(run['rows'],prior,strict=True):
        if 'hit' in r:
            assert [z[0] for z in r['wins']]==[z[0] for z in p['wins']]
            np.testing.assert_array_equal(r['q'][0],p['q'][0])
    assert sum('hit' in r for r in run['rows'])==71


def test_no_robust_nominal_rescue_from_fast_transit(run):
    r = json.loads((transit.ROOT/'results.json').read_bytes())
    rows = [x for x in run['rows'] if 'hit' in x]
    for i,k in enumerate(transit.ROLES):
        assert score.grades(rows,i)==r['stats'][k]['flag']
    assert r['stats']['transit']['flag']['stable_miss']==0
    assert r['stats']['future']['flag']['stable_miss']==1
    assert not any(v.get('advance') for v in r['stats'].values())
