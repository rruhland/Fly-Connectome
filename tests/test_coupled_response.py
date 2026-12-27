import json

import numpy as np
import pytest

from scripts.continual import coupled_response as c


def prior():
    return np.array(json.loads(c.PRIOR.read_bytes())['fits']['elbow'])


def test_untrained_equals_elbow_prediction():
    data = list(c.shape.records(c.logs.recorded()))
    for _,u,q,r,t in data:
        x = c.shape.basis(u,r,t)
        np.testing.assert_allclose(c.predict(x,c.Memory(prior()).fit()),c.shape.predict(x,prior()))


def test_response_preserves_steady_displacement_when_updated():
    m = c.Memory(prior())
    for _,u,q,r,t in c.shape.records(c.logs.recorded()):
        m.update(c.shape.basis(u,r,t),q)
    k = m.fit()
    assert m.n==18
    assert np.max(abs(k[0,1]))>0
    np.testing.assert_array_equal(k[:,:,8],np.diag(prior()[:,8]))
    off = ~np.eye(3,dtype=bool)
    assert not m.fit('independent')[off].any()
    assert not c.readout(k,'erase')[off].any()
    np.testing.assert_array_equal(c.readout(c.readout(k,'reverse'),'reverse'),k)


def test_test_encoder_cannot_change_own_incoming_forecast():
    data = list(c.shape.records(c.logs.recorded()))
    keys = list(c.histories(data))
    data[11][2][4,1] += 8
    changed = list(c.histories(data))
    for j in (0,1):
        np.testing.assert_array_equal(keys[j][3]['carry'],changed[j][3]['carry'])
    assert not np.array_equal(keys[2][3]['carry'],changed[2][3]['carry'])
    np.testing.assert_array_equal(keys[2][3]['frozen'],changed[2][3]['frozen'])


def test_malformed_trace_cannot_change_counts():
    m = c.Memory(prior())
    with pytest.raises(ValueError):
        m.update(np.ones((4,3,9)),np.full((4,3),np.nan))
    assert m.n==0


def test_summaries_include_held_turns():
    d = json.loads((c.ROOT/'results.json').read_bytes())
    for clock in ('recorded','nominal'):
        s = c.summarize(d['rows'],clock)
        assert s==d['stats'][clock]
        assert len(s['carry']['truth'])==6
        assert len(s['carry']['held'])==3
