import numpy as np

from scripts.experimental import tt697_anticipated_contact as C


def test_oriented_plane_and_moving_face():
    poses = np.zeros((2,11,6))
    poses[:, :, 4] = np.array([1.,-1.])[:,None]
    poses[:,:,1] = np.arange(11)/60.
    x = np.tile([0.,.173,0.,0.,-2.,0.],(2,1))
    z = C.strike(x,poses)
    np.testing.assert_allclose(z[0],z[1])
    np.testing.assert_allclose(z[:,0],.05)
    np.testing.assert_allclose(z[:,17],3.)
    np.testing.assert_allclose(z[:,19],3.52)


def test_predicted_motion_uses_saturated_reference_change():
    a,b = C.H.layers("linear")
    w = np.zeros((21,5))
    w[-5:] = np.diag(C.H.SCALE[-5:])
    s = np.zeros((2,15))
    d = np.array([np.ones(50),-np.ones(50)])
    limits = np.repeat(np.array([.1,-.4,.2])[:,None],6,axis=1)
    q = C.anticipate(s,d,limits,np.zeros((5,15)),(a,b,w))
    np.testing.assert_allclose(q[:,1,0],[.08,-.08])
    np.testing.assert_allclose(q[:,-1,0],[.2,-.4])


def test_response_reverses_and_is_bounded():
    rng = np.random.default_rng(5)
    z = rng.normal(size=(24,3))
    action = rng.normal(size=(24,8,3))
    y = action[:,:,0]*z[:,0:1]
    def changes(target):
        return C.emit(z,C.fit_response(z,action,target),np.eye(3))
    g = changes(y)
    np.testing.assert_allclose(g,-changes(-y))
    assert (z[:,0]*g[:,0]).mean()>.1
    assert np.linalg.norm(g,axis=1).max()<=.451*np.sqrt(3)
