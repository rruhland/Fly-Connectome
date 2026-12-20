import numpy as np
import pytest
from scripts.continual import motion_frame as frame,motion_innovation as learn,context_flight as recall
from scripts.continual import joint_conditioning as joint, release_transfer as release


@pytest.mark.parametrize('n',range(3,7))
def test_new_curvature_contrast(n):
    t = np.arange(n)/30
    p,v,a = np.array([0.,1.,2.]),np.array([.23,-.6,2.]),np.array([1.,-.2,-10.])
    x = p+t[:,None]*v+.5*t[:,None]**2*a
    np.testing.assert_allclose(learn.contrast(n)@x,a)
    np.testing.assert_allclose(frame.moments(x)[1],a)
    y,w = frame.project(x,a)
    np.testing.assert_allclose(y,x[-1])
    np.testing.assert_allclose(w,v+t[-1]*a)


def test_crossing_speed_is_continuous():
    dt,xy,v = frame.crossing(np.array([0.,0.,.2]),np.array([1.,0.,0.]),np.array([0.,0.,-10.]),0.)
    assert dt==pytest.approx(.2)
    np.testing.assert_allclose(xy,[.2,0.])
    np.testing.assert_allclose(v,[1,0,-2])
    assert frame.crossing(np.ones(3),np.zeros(3),np.zeros(3),0.) is None


def test_direction_and_innovation():
    rng = np.random.default_rng(61)
    v = rng.normal(size=(200,3))
    a = -.45*v+[0.,0.,-9.]
    table = frame.parameters(v,a,True)
    np.testing.assert_allclose(frame.read(table,v[0]),a[0],atol=2.e-5)
    mirror = np.array([-1.,-1.,1.])
    np.testing.assert_allclose(frame.read(table,mirror*v[0]),mirror*frame.read(table,v[0]))
    curves = []
    for role in ('online','static','reverse'):
        m = learn.Motion(table,role)
        for i in range(6):
            m.update(i*2,np.r_[0.,0.,1.-6*(i/30)**2,0.,0.,-12*i/30],0.)
        curves.append(m.trace[-1][2])
    assert curves[0]<curves[1]==0.<curves[2]
    assert curves[0]==pytest.approx(-curves[2])


def test_gaussian_memory():
    z,w = recall.combine([-2,2],4.,8.,False)
    assert w[-1]>w[0]>w[1]
    assert z>1.9 and w.sum()==pytest.approx(1.)
    np.testing.assert_allclose(recall.combine([1],2.,3.,True)[1],recall.combine([1],2.,3.,False)[1])
    assert recall.combine([2,-2],0.,0.,False)[0]==pytest.approx(0.)


def test_outcome_conditioning_rejects_cue_identity():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(4,8,12,20))
    y = np.tile(np.array([0.,1.,0.,1.])[:,None],(1,8))
    gram = joint.coefficients(x,y,np.ones(4)/4)
    assert not joint.conditional(gram)[1].any()
    k = np.arange(12).reshape(3,2,2)
    np.testing.assert_array_equal(release.resample(k,np.array([-1.,.5,4.])),[k[0],(k[0]+k[1])/2,k[2]])
