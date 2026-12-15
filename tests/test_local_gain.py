import numpy as np
from scripts.continual import local_gain as job


def test_never_predict_a_jump_at_zero_input():
    zero = np.zeros(5)
    model = job.Local()
    obs = job.packet(zero,zero,zero,zero+.02)
    np.testing.assert_allclose(model.predict(obs),.01)
    model.write(obs,zero+.02)
    assert np.min(model.predict(obs))>.018
    np.testing.assert_array_equal(model.predict(job.packet(zero,zero,zero,zero)),zero)


def test_drop_gains_and_restrictions():
    a,b = job.report(),job._read(job.ROOT/'results.json')
    for d in (a,b):
        d.pop('cpu')
        assert d['n']['carry']==d['n']['wins']+d['n']['faults']==2180
        assert not any(d['gates'].values())
    assert a==b
