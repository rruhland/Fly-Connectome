import numpy as np
import pytest

from scripts.continual.bounce_pan import Pan
from scripts.continual.bounce_survey import Lens


def test_camera_turn_follow_and_return_dont_change_survey():
    base = Lens(np.array([320.,240.]),np.eye(3),np.zeros(3),500.)
    pan = Pan(base)
    pose = np.array([0.,0.,1.,0.,0.,1.])
    point = pose[:3]+.006*pose[3:]
    assert pan.observe(.1,pose,[321,241]) is base
    assert pan.observe(.15,pose,[391,220]) is None
    assert pan.observe(.2,pose,[320,240]) is base
    assert not pan.updates
    assert pan.observe(.25,pose,[391,220]) is None
    new = pan.observe(.30,pose,[392,221])
    np.testing.assert_allclose(new.project(point),[391.5,220.5],atol=.01)
    assert pan.observe(.35,pose,None) is new
    assert pan.observe(.40,pose,[320,240]) is None
    again = pan.observe(.45,pose,[320,240])
    np.testing.assert_allclose(again.project(point),base.center)
    assert len(pan.updates)==2
    np.testing.assert_array_equal(base.rotation,np.eye(3))


def test_measured_motion_is_not_a_camera_turn():
    base = Lens(np.array([320.,240.]),np.eye(3),np.zeros(3),500.)
    pan = Pan(base)
    for i in range(6):
        pose = np.array([i*.05,0.,1.,0.,0.,1.])
        assert pan.observe(i/20,pose,base.project(pose[:3])) is base
    assert pan.observe(.3,pose,[391,220]) is None
    assert pan.observe(.5,pose,[391,220]) is None
    assert pan.observe(.55,pose,[380,200]) is None
    assert not pan.updates
    with pytest.raises(ValueError):
        pan.observe(.6,pose,[np.nan,2.])
