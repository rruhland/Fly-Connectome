import numpy as np
from scripts.continual import steering_time as core,steering_time_score as pilot,redirect_repeat_score as repeat


def test_reference_pursuit_respects_already_sent_rates():
    u = np.full((8,5),.2)
    source = -u
    limits = np.array([[.1]*5,[-1.]*5,[1.]*5])
    x = core.pursue(u,np.zeros(5),limits,source,3)
    np.testing.assert_array_equal(x[:3],source[:3])
    assert np.max(abs(x))<=.8
    np.testing.assert_allclose(x.sum(0),u.sum(0))


def test_rebuild_pilot():
    assert pilot.report()==pilot._read(pilot.ROOT/'results.json')


def test_rebuild_other_launches():
    assert repeat.report()==repeat._read(repeat.ROOT/'results.json')
