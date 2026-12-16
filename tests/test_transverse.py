import numpy as np
from scripts.continual import transverse as policy,transverse_score as test,aim_freedom as aim


def test_perpendicular_when_unsaturated_and_symmetric_when_clipped():
    rng = np.random.default_rng(381)
    for _ in range(50):
        u = rng.uniform(-.6,.6,5)
        q = rng.uniform(-.01,.01,5)
        stride = np.full(5,.08)
        def step(g):
            return policy.adjust(u,q,np.zeros(5),stride,g)
        assert abs(u@(step(.25)-u))<1.e-12
        np.testing.assert_allclose(step(8.)+step(-8.),2*u,atol=1.e-15)
        assert np.max(abs(step(8.)))<=.8
        np.testing.assert_array_equal(step(0.),u)


def test_zero_gain_and_nominal_prefix():
    u = np.full((8,5),.21)
    q = np.zeros_like(u)
    limits = np.tile([.08,-1.,1.],(5,1)).T
    q[:,0] = .2
    x = policy.replay(limits,q[3]*0.,u,q,.25)
    np.testing.assert_array_equal(x[:2],u[:2])
    assert np.any(x[2:]!=u[2:])


def test_recount_all_branches():
    d = test._read(test.ROOT/'results.json')
    assert d==test.report()
    assert d['scores']['center']['legal']==45
    assert d['trials']==210+2*sum(v['legal'] for v in d['scores'].values())


def test_drift_and_aim_comparisons():
    assert aim.drift([.25],[1.])==.48 and aim.drift([-.23],[-2.])==-.48
    d = aim._read(aim.ROOT/'results.json')
    assert all(aim.digest(k)==v for k,v in d['pins'].items())
    for v in d['scores'].values():
        assert v['legal']==45+v['saved']-v['displaced']
        assert v['stable']<=v['legal']<=v['hit']<=70
