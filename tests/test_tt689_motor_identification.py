import numpy as np
from scripts.experimental import tt689_motor_identification as T


def test_fixed_responses_are_motor_local():
    weights,_ = T.layers("motor")
    assert not weights[:5].any()
    for m in range(5):
        rows = np.where(np.any(weights[:,m*T.N:(m+1)*T.N],axis=1))[0]
        np.testing.assert_array_equal(rows,[m+5,m+10,m+15])


def test_predicted_angle_and_lag_preserve_commanded_reference():
    rng = np.random.default_rng(1)
    a,b = T.layers("motor")
    model = a,b,rng.normal(size=(21+len(b),5))
    state = rng.normal(size=(9,15))
    u = rng.normal(size=(9,5))
    result = T.step(state,u,model)
    np.testing.assert_allclose(result[:,:5]+result[:,10:],state[:,:5]+state[:,10:]+u)
    np.testing.assert_allclose(result[:,:5]-state[:,:5],result[:,5:10])


def test_windows_preserve_clock_and_arm():
    seq = np.arange(2*9*15).reshape(2,9,15)
    w = T.windows([seq])
    assert w.shape==(4,2,6,15)
    np.testing.assert_array_equal(w[2],seq[:,2:8])
