import sys
import numpy as np
from scripts.continual import live_blade as j,live_blade_score as s,blade_credit


def test_prior_matches_earlier():
    with np.load(j.PRIOR) as f:
        p = blade_credit.dataset(set())[0]
        assert int(f['count'])==p.count==41
        np.testing.assert_allclose(f['weights'],p.weights,atol=1e-12)
        np.testing.assert_allclose(f['cov'],p.cov,atol=1e-12)


def test_camera_gap_and_wrong_direction_skip_feedback():
    a = dict(x=[0.,-1.5,.9,0.,-2.,0.])
    b = dict(x=[0.,-1.54,.9,0.,1.,0.])
    assert j.crossing(None,0.,[a,b]) is None
    assert j.crossing(None,0.,[dict(x=None),b]) is None
    assert j.crossing(None,0.,[a]) is None


def test_reconstruct_complete_blade_games():
    sys.setrecursionlimit(5000)
    d = j._read(s.ROOT/'results.json')
    assert s.report()==d
    assert d['branches']==[]
    assert d['criteria']['ordinary']['changed']==10
    assert d['panels']['online']['total']==24 and d['commands']==2451
    assert sum(x['observed'] is not None for x in d['earned'])==12
    assert all(z['before']==z['after'] for z in d['matched']['ordinary'])
