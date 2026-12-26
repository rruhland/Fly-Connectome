import numpy as np
import pytest
from scripts.continual import table_queue as trial, table_queue_score as measure


def test_asynchronous_channels_and_new_serve():
    pipe = trial.Delivery(2,1)
    for j in range(7):
        assert pipe.observe(2*j)==((j-2,2*(j-2)) if j>=2 else (None,None))
        u = np.full(5,.1*j)
        v = pipe.issue(u)
        u.fill(np.nan)
        np.testing.assert_allclose(v,.1*max(0,j-1))
        assert pipe.accepted==(j-1 if j else None)
    pipe.clear()
    assert pipe.observe(42)==(None,None)
    assert pipe.accepted is None and not pipe.issue(np.ones(5)*.7).any()


def test_zero_latency_still_checks_limits():
    ch = trial.Delivery(0,0)
    assert ch.observe(None)==(0,None)
    np.testing.assert_array_equal(ch.issue(np.full(5,.8)),np.full(5,.8))
    for u in (np.full(5,.801),np.full(5,np.nan),np.zeros(4)):
        with pytest.raises(ValueError):
            ch.issue(u)


def test_delayed_observation_audit_resets_on_serve():
    p = dict(obs=[[False,k,k+1,k-1] for k in range(5)])
    g = dict(points=[p,p])
    views = measure.views([g,g],[2,1])
    for age,row in zip((2,1),views):
        for point in row['points']:
            assert [x[1] for x in point['obs']]==[None]*age+list(range(5-age))
            assert [x[2:] for x in point['obs']]==[x[2:] for x in p['obs']]


def test_remove_best_is_paired():
    s = measure.compare(dict(ids=[3,8,2],scores=[0,7,2]),dict(ids=[3,8,2],scores=[2,0,1]))
    assert (s['net'],s['without_best'],s['failed'],s['saved'])==(6,-1,[3],[8])
