from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.continual.bounce_pivot import Pivot, residual
from scripts.continual.bounce_survey import Lens
from scripts.continual.bounce_wrist import estimate


def scene(degrees=7.):
    pose = np.array([0.,0.,1.,0.,0.,1.])
    table = Lens(np.array([320.,240.]),np.eye(3),np.zeros(3),500.)
    wrist = replace(table,origin=np.array([.25,0.,.35]))
    rot = Rotation.from_euler("yz",[6.,degrees],degrees=True).as_matrix()
    actual = replace(table,rotation=rot)
    ball = np.array([.165,.022,1.])
    mark = actual.project(pose[:3]+.006*pose[3:])
    pair = tuple(np.r_[lens.project(ball),1.] for lens in (actual,wrist))
    return table,wrist,pose,ball,mark,pair


@pytest.mark.parametrize("degrees",[7.,-7.])
def test_compensate_twist_without_integrating_it(degrees):
    table,wrist,pose,ball,mark,pair = scene(degrees)
    pivot = Pivot(table)
    assert pivot.observe(0.,pose,mark,wrist,pair) is None
    first = pivot.observe(.05,pose,mark,wrist,pair)
    assert pivot.fits==0
    assert np.linalg.norm(estimate(first,wrist,*pair)["fused"]-ball)>.005
    for i in range(2,16):
        lens = pivot.observe(.05*i,pose,mark,wrist,pair)
        np.testing.assert_allclose(lens.project(pose[:3]+.006*pose[3:]),mark,atol=1.e-7)
        assert np.linalg.norm(estimate(lens,wrist,*pair)["fused"]-ball)<.001
    assert pivot.fits==14
    np.testing.assert_array_equal(table.rotation,np.eye(3))


def test_abstain_on_bad_geometry_and_missing_or_stale_marks():
    table,wrist,pose,_,mark,pair = scene()
    axis = pose[3:]
    assert residual(table,table,axis,pair) is None
    assert residual(table,wrist,axis,(np.r_[table.center,10.],pair[1])) is None
    pivot = Pivot(table)
    for i in range(5):
        assert pivot.observe(.05*i,pose,table.center,wrist,pair) is table
    pivot.observe(.25,pose,mark,wrist,pair)
    for t,p in ((.3,pair),(.35,(None,pair[1])),(.4,(pair[0],None)),(.8,pair)):
        pivot.observe(t,pose,mark,wrist,p)
    assert pivot.fits==0 and pivot.angle==0.
    pivot.observe(.85,pose,None,wrist,pair)
    assert pivot.fits==0
    pivot.observe(.9,pose,mark,wrist,pair)
    assert pivot.fits==1
