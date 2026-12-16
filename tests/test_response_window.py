from itertools import product
import numpy as np
from scripts.continual import response_window as window


def test_inverse_saturated_displacement():
    rng = np.random.default_rng(377)
    limits = np.tile([.09,-1.,1.],(5,1)).T
    for _ in range(100):
        start,goal = rng.uniform(-1.,1.,(2,5))
        warm,room = rng.integers(0,30,2)
        target = rng.uniform(-1.,1.,(25,5))
        x = start+np.clip(target-start,-.8*limits[0]*warm,.8*limits[0]*warm)
        actual = (abs(x-goal)<=.8*limits[0]*room).all(1)
        bounds = window.box(start,warm,goal,room,limits)
        np.testing.assert_array_equal(window.coverage(target,*bounds),actual)


def test_integer_curve_matches_grid():
    limits = np.tile([.09,-1.,1.],(5,1)).T
    rng = np.random.default_rng(376)
    a,b = np.sort(rng.integers(-1,2,(2,12,5)),axis=0)
    rescue = np.arange(12)<4
    outcomes = [window.coverage(z,a,b) for z in product([-1.,0.,1.],repeat=5)]
    curve = window.frontier(a,b,rescue,limits)
    assert len(curve)==1+max(sum(x&rescue) for x in outcomes)
    for p in curve:
        assert (-p['lost'],p['saved'])==max((-sum(~x&~rescue),sum(x&rescue)) for x in outcomes if sum(x&rescue)>=p['k'])
