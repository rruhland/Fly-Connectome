import numpy as np
import pytest

from scripts.continual import flight_band as band


def test_inactive_examples_retain_memory():
    for d in (None, 0., band.LIMIT, -band.LIMIT):
        assert band.learn(-2., .5, [0.]*5, d, 3.)==-2.


def test_step_is_minimal_for_active_constraint():
    for sign in (1.,-1.):
        d = sign*(band.LIMIT+1.5)
        y = band.learn(3., 1., [2.,-.5,-.5,-.5,1.], d, 3.)
        assert y==pytest.approx(.5+sign*.5)
        assert (d-3*(y-.5))==pytest.approx(sign*band.LIMIT)
        assert abs(d-3*(y-.5-.01*sign))>band.LIMIT


def test_bounds_and_validity():
    assert band.learn(0.,2.,[0.]*5,80,3.)==3.
    assert band.learn(0.,-2.,[0.]*5,-80,3.)==-3.
    for drift,slope in [(np.nan,3.),(1.,0.),(1.,np.inf)]:
        with pytest.raises(ValueError):
            band.learn(0.,1.,[0.]*5,drift,slope)


def test_learner_does_not_relabel_visual_evidence():
    class Camera:
        def read(self,x):
            return dict(estimate=x)
        def update(self,x,cue,lesson,origin):
            assert cue==dict(estimate=x)
        def correction(self):
            return 0.
    a,b = (band.memory(Camera,3.,sign)() for sign in (1,-1))
    for camera in (a,b):
        cue = camera.read(0.)
        assert cue['estimate']==0.
        camera.update(0.,cue,dict(drift=band.LIMIT+3.),[0.]*5)
        assert camera.correction()==0.
    assert a.read(1.)['estimate']==pytest.approx(2.)
    assert b.read(1.)['estimate']==pytest.approx(0.)
