import numpy as np
from scripts.experimental import tt691_scheduled_tracking as T


def test_finite_effects_match_known_linear_arm():
    rng = np.random.default_rng(691)
    s = rng.normal(size=(10,15))
    stride = np.full(5,.08)
    w = rng.normal(size=(20,5))*.05
    model = *T.H.layers("linear"),np.vstack([np.zeros(5),w*T.H.SCALE[:,None]])
    a,b = T.response(s,rng.normal(size=(10,5)),model,stride)
    left,right = T.B.dynamics(w)
    for x,y in zip(a,b,strict=True):
        np.testing.assert_allclose(x,left,atol=1.e-11)
        np.testing.assert_allclose(y,right*stride,atol=1.e-11)


def test_constant_response_reproduces_stationary_gain():
    from scripts.experimental.tt4_transfer_trial import _read
    w = np.array(_read(T.B.MODEL)["w"])
    stride = np.full(5,.086)
    a,b = T.B.dynamics(w)
    k = T.B.compile_gain(w,stride)
    ks = T.gains(([a]*10,[b*stride]*10),T.terminal(w,stride))
    np.testing.assert_allclose(ks,np.tile(k,(10,1,1)),atol=1.e-10)
