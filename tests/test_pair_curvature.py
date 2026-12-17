import numpy as np
from scripts.continual import pair_curvature as study,curvature_policy as policy


def test_compare_ignores_easy_inputs_and_counts_ties():
    keep,score = study.comparisons(np.array([[1,1,1],[0,1,0]]),np.array([[0,1,2],[1,2,2]]))
    assert keep.tolist()==[False,True]
    assert score.tolist()==[.75]


def test_centering_and_full_differences_agree():
    rng = np.random.default_rng(421)
    x,y = rng.normal(size=(5,7,4)),rng.normal(size=(5,7,1))
    a = np.einsum('ijk,ijl->kl',study.center(x),study.center(y))
    diff = lambda z: z[:,:,None,:]-z[:,None,:,:]
    b = np.einsum('ijhk,ijhl->kl',diff(x),diff(y))
    np.testing.assert_allclose(2*7*a,b)


def test_indefinite_penalty():
    h = np.diag([1.,-1.,0.])
    np.testing.assert_allclose(policy.inverse(h),np.diag([1./1.1,10.,10.]))


def test_decoder_and_invariance_to_common_reward_offsets():
    rng = np.random.default_rng(71)
    f = rng.normal(size=(14,7))
    d = rng.normal(size=(14,11,15))
    u = rng.normal(size=(14,11,90))
    y = rng.integers(0,2,size=(14,11)).astype(float)
    m = policy.Policy(f,d,u,y)
    shifted = study.Model(f,d,u,y+np.arange(14)[:,None])
    for k in study.ROLES:
        np.testing.assert_allclose(m.model.weights[k],shifted.weights[k],atol=1.e-10)
        assert m.read(k,f[0]).shape==(18,5)
