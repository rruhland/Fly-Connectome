import cv2
import numpy as np
import pytest

from scripts.bouncing.outline_audit import project
from scripts.continual.bounce_outline import match, normal, outlines, separation


def views(n,xy):
    point = np.asarray(xy)
    j = np.column_stack([np.eye(2),-point])
    shape = 65**2*j@(np.eye(3)-np.outer(n,n))@j.T
    return [320.,240.]+point*600.,shape


def test_reject_head_on_missing_and_malformed_ellipses():
    assert normal(None,None) is None
    assert normal([30,40],np.eye(2)) is None
    assert normal([320,240],np.eye(2)) is None
    assert normal([320,240],np.diag([1200.,-5.])) is None
    assert normal([320,240],np.diag([100.,np.nan])) is None
    with pytest.raises(ValueError):
        normal([310.,220.],np.eye(2),0.)


def test_moving_disk_is_not_a_change_of_normal():
    n = np.array([.09,-1.,-.17])
    n /= np.linalg.norm(n)
    a,b = [views(n,p) for p in ([.18,.25],[.12,.10])]
    np.testing.assert_allclose(normal(*a),n,atol=1.e-10)
    assert separation(normal(*a),normal(*b))<1.e-8
    assert separation(normal(*a,None),normal(*b,None))>5.
    assert separation(None,normal(*b)) is None


def test_static_lookalike_is_not_a_lift():
    pair = lambda y:(np.array([300.,y]),np.diag([3600.,256.]))
    a,b,c = pair(260.),pair(230.),pair(400.)
    start,end = [c,a],[c,b]
    first,last = match(start,end,.038)
    np.testing.assert_array_equal(first[0],a[0])
    np.testing.assert_array_equal(last[0],b[0])
    assert match(start,[pair(10.)],.038) is None
    assert match(start,[],0.) is None


def test_projected_rim_and_duplicate_candidate():
    n = np.array([0.,-1.,-.26])
    n /= np.linalg.norm(n)
    image = np.zeros((480,640,3),np.uint8)
    for xy in ([.1,.07],[-.2,.16]):
        p = project(np.r_[xy,.7],n,600.)
        cv2.fillConvexPoly(image,np.rint(16*p).astype(np.int32),(24,28,173),cv2.LINE_AA,shift=4)
    candidates = outlines(image)
    assert len(candidates)==2
    assert all(separation(normal(*c),n)<1.2 for c in candidates)
