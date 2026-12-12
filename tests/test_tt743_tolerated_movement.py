import numpy as np
from scripts.experimental import tt743_tolerated_movement as T


def test_recursion_matches_regularized_kernel_solve():
    rng = np.random.default_rng(15)
    x = rng.normal(size=(16,6))*.3
    y = rng.normal(size=(16,40))
    c = T.Correction()
    for k,v in zip(x,y,strict=True):
        c.add(k,v-c.read(k))
    gram = np.exp(-.5*np.sum((x[:,None]-x[None])**2,axis=2))
    np.testing.assert_allclose(c.w,np.linalg.solve(gram+.1*np.eye(len(x)),y),atol=1.e-10)


def test_untested_directions_are_unchanged_and_success_protected():
    a = np.array([0.,0.])
    b = np.array([1.,0.])
    y = np.array([True,True,False,True])
    np.testing.assert_array_equal(T.innovation([.51,8.],a,b,y),[-.26,0.])
    np.testing.assert_array_equal(T.innovation([1.,8.],a,b,y),[0.,0.])
