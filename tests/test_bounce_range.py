import numpy as np
import pytest

from scripts.continual.bounce_range import Range
from scripts.continual.bounce_survey import Lens


def track(adaptive=True):
    # The central fixed-camera ray is horizontal in the calculation
    # of range, with 45 degree downward inclination in world space.
    lens = Lens(np.zeros(2),np.eye(3),np.array([0.,-1.,1.]),500.)
    lens.rotation = np.array([[1.,0.,0.],[0.,-1.,-1.],[0.,1.,-1.]])
    lens.rotation[1:] /= np.sqrt(2)
    return Range(lens,np.zeros(3),adaptive=adaptive)


def sight(f,t,p,*,error=0.,paired=True):
    mark = np.r_[f.lens.project(p),1.e-4]
    return f.observe(t,np.asarray(p)+[error,0,0],(mark,mark if paired else None))


def test_range_correction_needs_descent_and_uses_fixed_ray():
    f = track()
    sight(f,0.,[0.,0.,.16])
    sight(f,.05,[0.,0.,.10])
    p = [.004,-.025,.03]
    mark = np.array([0.,0.,5.])
    result = f.observe(.10,p,(mark,mark))
    np.testing.assert_allclose(result,np.zeros(3),atol=1.e-10)
    assert f.changes==1
    with pytest.raises(ValueError,match="exposure"):
        f.observe(.10,p,(mark,mark))


@pytest.mark.parametrize("kind",["gap","missing","mono","up","near","huge"])
def test_keep_existing_estimate_without_support(kind):
    f = track()
    sight(f,0.,[0.,0.,.09 if kind=="up" else .16])
    sight(f,.05,[0.,0.,.10],paired=kind!="mono")
    if kind=="missing":
        assert f.observe(.075,None,(None,None)) is None
    p = [0.,0.,0.] if kind=="near" else [.006,-.025,.03]
    if kind=="huge":
        p[1] = -.15
    mark = np.array([0.,0.,5.])
    np.testing.assert_array_equal(f.observe(.2 if kind=="gap" else .1,p,(mark,mark)),p)
    assert f.changes==0


def test_learned_noise_uses_earlier_high_sightings_only():
    f = track()
    fixed = track(False)
    for eye in (f,fixed):
        for i in range(4):
            sight(eye,.05*i,[0.,0.,.25-.05*i],error=.002)
        sight(eye,.20,[0.,0.,0.],error=.004)
    assert f.threshold()==pytest.approx(.006)
    assert f.changes==0 and fixed.changes==1
