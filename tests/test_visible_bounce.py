import numpy as np
from scripts.continual import visible_bounce as b,visible_score as s


def test_post_bounce_preserves_issued_commands():
    paths = np.random.default_rng(3).uniform(-.75,.75,(2,46,5))
    limits = np.array([[.06]*5,[-1.]*5,[1.]*5])
    for at in (None,17):
        v = np.stack([b.commands(paths,np.zeros(5),limits,lag,at) for lag in (0,1)])
        assert abs(v).max()<=.8
        np.testing.assert_array_equal(v[0,:,:,:6],v[1,:,:,:6])
        for option in (1,2):
            np.testing.assert_array_equal(v[:,:,option,:at],v[:,:,0,:at])
            np.testing.assert_array_equal(v[:,option-1,option],v[:,option-1,0])


def test_reproduction():
    assert s.report()==s._read(s.ROOT/'results.json')
