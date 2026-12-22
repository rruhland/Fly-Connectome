import numpy as np
import pytest

from scripts.continual.bounce_pan import Pan
from scripts.continual.bounce_survey import Lens
from scripts.continual.bounce_sweep import Sweep


def fixture():
    lens = Lens(np.array([320.,240.]),np.eye(3),np.zeros(3),500.)
    return lens,np.array([0.,0.,1.,0.,0.,1.])


def test_only_residual_bearing_motion_updates_lens():
    lens,pose = fixture()
    sweep = Sweep(lens)
    for i in range(8):
        pose[:2] += [.02,.01]
        mark = lens.project(pose[:3]+.006*pose[3:])
        assert sweep.observe(i*.05,pose,mark) is lens
    assert sweep.followed==0 and not sweep.updates
    for i in range(1,9):
        pose[:2] -= [.015,.007]
        point = pose[:3]+.006*pose[3:]
        mark = lens.project(point)+np.array([12.,-3.])*i
        current = sweep.observe(.35+i*.05,pose,mark)
        if i==1:
            assert current is None
        else:
            np.testing.assert_allclose(current.project(point),mark,atol=1.e-8)
    assert sweep.followed==7
    assert sweep.observe(.8,pose,None) is None
    assert sweep.observe(.85,pose,mark) is not None
    np.testing.assert_array_equal(lens.rotation,np.eye(3))


def test_stationary_jump_and_outlier_follow_original_pan():
    lens,pose = fixture()
    sweep = Sweep(lens)
    pan = Pan(lens)
    for i,x in enumerate((320,320,345,320,320,400,400,400,400,400,320,320)):
        a = sweep.observe(i*.05,pose,[x,240])
        b = pan.observe(i*.05,pose,[x,240])
        assert (a is None)==(b is None)
        if a is not None:
            np.testing.assert_array_equal(a.rotation,b.rotation)
    assert sweep.followed==0 and sweep.updates==pan.updates


def test_gap_cannot_count_as_motion_and_no_invalid_alignment():
    lens,pose = fixture()
    tracker = Sweep(lens)
    for t,x in ((0,320),(.05,335),(.4,350),(.45,365)):
        tracker.observe(t,pose,[x,240])
    assert tracker.followed==0
    assert tracker.current is lens
    with pytest.raises(ValueError):
        tracker.observe(np.nan,pose,[380,240])
    with pytest.raises(ValueError):
        tracker.observe(.5,pose,[np.inf,240])
    tracker.observe(.50,pose,[900,240])
    tracker.observe(.55,pose,[915,240])
    assert tracker.observe(.60,pose,[930,240]) is None
    assert tracker.current is lens
