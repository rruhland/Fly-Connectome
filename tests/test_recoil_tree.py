import gzip
import json
import numpy as np
import pytest

from scripts.continual import recoil_tree as c, recoil_tree_score as s


def test_tree_likelihood_identity():
    from math import prod
    x = [(0,1),(1,0),(1,0),(0,1),(0,1),(1,0)]
    y = [0,0,1,0,0,1]
    def likelihood(indices):
        n = win = 0
        prob = 1.
        for i in indices:
            p = (win+.5)/(n+1.)
            prob *= p if y[i] else 1-p
            n += 1
            win += y[i]
        return prob
    root = c.Node()
    prob = 1.
    for u,v in zip(x,y,strict=True):
        p = root.estimate(u,(0,))
        assert p==root.estimate(u,(0,),y=v)
        prob *= p if v else 1-p
    branch = prod(likelihood([i for i,row in enumerate(x) if row[0]==j]) for j in (0,1))
    assert prob==pytest.approx(.5*(branch+likelihood(range(len(y)))))


def test_features_only_see_past_response():
    a = c.Motion()
    a.observe([2.,1.,0.])
    assert not a.features([2.,3.,0.])
    a.observe([4.,4.,0.])
    assert all(x[-1]==0 for _,_,x in a.features([14.,14.,0.]))
    a.observe([6.,6.,0.])
    assert all(x[-1]==1 for _,_,x in a.features([2.,2.,0.]))
    with pytest.raises(ValueError):
        a.observe([1.,2.,np.nan])


def test_saved_scores():
    d = json.loads(gzip.decompress((s.ROOT/'results.json.gz').read_bytes()))
    assert all(s.util.digest(k)==h for k,h in d['pins'].items())
    assert json.loads(json.dumps(s.summarize(d['rows'])))==d['stats']
    assert d['stats']['desk']['late']['shared']['fp']==1
    assert d['stats']['desk']['late']['shared']['tp']==0
    assert not any(d['stats']['extra']['transfer'].values())
    assert d['stats']['extra']['late']['events']==50
    assert d['stats']['bounce']['response']==[0,676]


def test_missing_half_read_not_visible_until_next_decision():
    from scripts.continual import recoil_tree_timing as check
    path = np.array([[0.,1.],[2.,3.],[3.,4.],[4.,7.],[8.,9.]])
    a = check.known(path)
    path[2:] += 7.
    b = check.known(path)
    np.testing.assert_array_equal(a,[[2.,2.],[2.,4.]])
    np.testing.assert_array_equal(b[0],a[0])
    np.testing.assert_array_equal(b[1]-a[1],7.)


def test_causal_sensitivity():
    d = json.loads(gzip.decompress((s.ROOT/'timing.json.gz').read_bytes()))
    assert all(s.util.digest(k)==h for k,h in d['pins'].items())
    assert d['initial']['bounce']['desk']['gain']>0>d['initial']['bounce']['desk']['worst']
    u = d['comparisons']['both']
    assert u['changed']['desk']==17
    assert not any(y for v in u['stats'].values() for y in v['transfer'].values())
    h = u['stats']['desk']
    assert h['late']['shared']['tp']==2 and h['late']['shared']['fp']==2
    assert h['held']['shared']['tp']==0
