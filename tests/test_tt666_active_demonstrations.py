import numpy as np
from scripts.experimental import tt666_active_demonstrations as T


def test_correction_cannot_spoil_an_original_nominal_success():
    v = np.array([[[3.,1.,.6],[0.,0.,0.]],[[7.,0.,0.],[-2.,1.,1.2]],[[7.,0.,0.],[-2.,1.,1.2]]])
    assert T.choose(v)==0


def test_robust_targets_preferred_and_old_kept_on_close_tie():
    v = np.array([[[0.,1.,1.2],[-4.,1.,1.27]],[[0.,1.,1.2],[6.,0.,0.]],[[0.,1.,1.2],[-4.,1.,1.27]]])
    assert T.choose(v)==0
    v[:,1,:] = [-.05,1.,1.2]
    assert T.choose(v)==0
    v[:,1,:] = [-1.,1.,1.2]
    assert T.choose(v)==1


def test_search_uses_correlated_movement_variation():
    rng = np.random.default_rng(666)
    base = rng.normal(size=50)
    variation = rng.normal(size=50)
    factors = np.outer(np.array([.3,-.4]),variation)
    first = T.propose(base,factors,rng)
    half = T.N//2
    np.testing.assert_allclose(first[:half]+first[half:],np.tile(2*base,(half,1)),atol=1.e-12)
    later = T.refine(base,first,np.arange(T.N),factors,rng)
    assert first.shape==later.shape==(T.N,50)
    assert np.linalg.matrix_rank(later-base,tol=1.e-9)==1
