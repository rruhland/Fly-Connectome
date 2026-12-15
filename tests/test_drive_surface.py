import numpy as np
from scripts.continual import drive_surface as learner,drive_surface_score as score


def test_following_common_prefix():
    paths = np.random.default_rng(1).uniform(-.65,.65,(2,46,5))
    limits = np.array([[.05]*5,[-1.]*5,[1.]*5])
    ref = np.zeros(5)
    out = learner.commands(paths,ref,limits)
    for i in range(4):
        np.testing.assert_array_equal(out[i,i],learner.timing.pursue(paths[i%2],ref,limits,3*(i//2),0))
        for j in range(4):
            np.testing.assert_array_equal(out[i,i,:6],out[i,j,:6])
    assert np.max(abs(out))<=.8


def test_native_records():
    assert score.report()==score._read(score.ROOT/'results.json')
