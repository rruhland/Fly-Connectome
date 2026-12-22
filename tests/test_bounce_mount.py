import cv2
import numpy as np
import pytest

from scripts.continual.bounce_mount import Mounted, infer, outline, projection
from scripts.continual.bounce_survey import Lens


class Body:
    sign = (1,1)

    def pose(self,q):
        q = np.atleast_2d(q)
        t = q[:,4]
        return np.column_stack((q[:,1:3],np.ones(len(t)),-np.sin(t),np.zeros(len(t)),np.cos(t)))


def test_varying_poses_recover_shape():
    rng = np.random.default_rng(4832)
    body = Body()
    lens = Lens(np.zeros(2),np.eye(3),np.array([-.2,.1,.3]),400.)
    rows = []
    t = np.deg2rad(-28)
    n = np.array([-np.sin(t),0.,np.cos(t)])
    plane = np.array([[np.cos(t),0.,np.sin(t)],[0.,1.,0.]])
    shape = plane.T @ np.array([[.005,.001],[.001,.006]]) @ plane + .0001*np.outer(n,n)
    for i in range(65):
        q = rng.uniform(-.5,.5,5)
        j = projection(lens,body,q)
        rows.append((q,j @ shape @ j.T))
    assert infer(lens,body,rows).degrees == pytest.approx(-28.,abs=1.e-5)
    with pytest.raises(ValueError,match="independent"):
        infer(lens,body,rows[:1]*20)
    with pytest.raises(ValueError,match="more"):
        infer(lens,body,rows[:8])
    changed = Mounted(body,-28.)
    np.testing.assert_allclose(changed.pose(np.zeros(5))[0,3:],n)
    assert changed.tangent(np.zeros(5))[3,4] == pytest.approx(-np.cos(t))


def test_red_face_outline_rejects_clipped_edge():
    frame = np.zeros((240,320,3),np.uint8)
    assert outline(frame) is None
    cv2.ellipse(frame,(120,90),(50,20),19,0,360,(222,24,24),-1)
    center, moment = outline(frame)
    assert center == pytest.approx([120.,90.],abs=.2)
    assert np.sqrt(np.linalg.eigvalsh(moment)) == pytest.approx([20.,50.],abs=.4)
    assert outline(frame[:,:110]) is None
