import gzip
import json

import numpy as np
import pytest

from scripts.continual import contact_span as train, contact_span_screen as screen
from scripts.continual import shared_drift as drift


def test_score_for_each_time_blends_response_pair_before_minimum():
    # Each arm independently has a bad time. The paired minimum uses one
    # timing per launch for both arms.
    x = np.array([[0.,10.,10.],[10.,10.,0.]])
    m,s = train.risk(x)
    assert m==pytest.approx((3.4+10+3.4)/3)
    assert s==pytest.approx(.5*(m+3.4))
    assert train.risk(x[::-1,::-1])==pytest.approx((m,s))


def test_wrong_memory_carries_permuted_cross_joint_uncertainty():
    state = np.arange(600.)
    p = state[24:].copy().reshape(24,24)
    screen.swap(state)
    assert tuple(state[[0,8,16]])==(8,0,16)
    q = state[24:].reshape(24,24)
    assert q[9,16]==p[1,16] and q[3,11]==p[11,3]
    screen.swap(state)
    np.testing.assert_array_equal(state,np.arange(600.))


def test_credit_reproduces_readout_and_film_summaries():
    fits = screen.models([])
    base = json.loads(gzip.decompress(train.BASE.read_bytes()))
    for k in train.FITS:
        f = fits[k]
        assert f['credit'].shape==(56,21,101)
        np.testing.assert_allclose(train.prior.backwards(base['seeds'],np.array(base['revision']),
                      f['credit']),f['backed'],atol=.0000051,rtol=0)
    data = json.loads((train.ROOT/'screen.json').read_bytes())
    for k,rows in data['groups'].items():
        assert screen.summary(rows)==data['stats'][k]
        for arm in data['stats'][k].values():
            assert arm['hits']==arm['floor'][0]
            assert np.all(np.diff(arm['floor'])<=0)
    assert [data['stats']['gentle'][k]['floor'][4] for k in ('flex','span')]==[26,32]


def test_slope_rejects_duplicate_and_out_of_window_samples():
    o = dict(time=.6,rise=.05*drift.motor.G)
    obs = dict(samples=[None,dict(t=.517,y=.3),dict(t=.535,y=.01),dict(t=.535,y=-.1)])
    e = dict(frames=[dict(opening=o,obs=obs)])
    assert drift.slope(e) is None
    obs['samples'] += [dict(t=.585,y=.015),dict(t=.7,y=0)]
    assert drift.slope(e)==pytest.approx(.1)
    assert drift.slope(dict(frames=[])) is None


def test_only_hindsight_can_read_current_departure():
    v = np.array([-.1,.1])
    for mode in drift.MODES:
        a = drift.weight([.1],v,mode,.1)
        b = drift.weight([.1],v,mode,-.1)
        assert np.array_equal(a,b)==(mode!='oracle')
    assert drift.weight([.1],v,'reverse')[0]>drift.weight([.1],v,'spread')[0]
    data = json.loads(gzip.decompress((drift.ROOT/'results.json.gz').read_bytes()))
    for key,rows in data['results'].items():
        assert drift.summary(rows)==data['stats'][key]
        memory = []
        for row in rows:
            if row['offer']==0:
                memory = []
            assert row['predicted']==(np.mean(memory) if memory else None)
            if row['slope'] is not None:
                memory.append(row['slope'])
