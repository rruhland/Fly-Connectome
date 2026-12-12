import numpy as np
from scripts.experimental import tt692_reaching as T


def test_motor_keys_describe_required_change_of_reference():
    rng = np.random.default_rng(692)
    x = rng.normal(size=(10,15))
    goal = rng.normal(size=(10,15))
    keys = T.achieved(x,goal)*T.SCALE
    assert keys.shape==(10,5,6)
    np.testing.assert_allclose(keys[:,:,5],goal[:,:5]+goal[:,10:]-x[:,:5]-x[:,10:])
    np.testing.assert_allclose(keys[:,:,3]+x[:,:5],goal[:,:5])


def test_learn_single_command_from_achieved_endpoints():
    rng = np.random.default_rng(692)
    paths = np.zeros((256,6,15))
    paths[:,:,0:5] = rng.uniform(-.25,.25,size=(256,1,5))
    paths[:,-1,10:] = np.array([-.055,-.04,0.,.03,.05])
    model = T.Inverse(paths,np.full(6,.08))
    u = model.issue(4,paths[0,4],paths[0,5])
    np.testing.assert_allclose(u[:5],paths[0,5,10:]/.08,atol=1.e-10)
    assert u[5]==0.


def test_inverse_sees_only_last_five_controls():
    h = [dict(ref=np.zeros(6)) for i in range(25)]
    f = T.controller(h,h,(np.ones(6),),"unseen",{},np.ones(15))
    for i in range(5):
        np.testing.assert_array_equal(f(i,None,None,None,None),np.zeros(6))
