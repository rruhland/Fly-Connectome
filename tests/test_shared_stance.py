import numpy as np

from scripts.continual import shared_stance as shared


def test_select_nearby_configuration_before_combining_examples():
    samples = np.zeros((4,2,12))
    samples[:,:,10] = 18.
    samples[:,:,0] = [1.4,-1.4]
    samples[:,1,-1] = .1
    limits = np.array([[.08]*5,[-2.]*5,[2.]*5])
    pose = shared.fit_pose(samples,np.ones(4),np.full(5,.04),limits,[np.zeros(5)])
    assert pose[0]>1.3
    np.testing.assert_array_equal(pose[1:],np.zeros(4))


def test_prefix_independent_of_future_and_lead():
    r = dict(options=np.zeros((2,12)),lead=5)
    r['options'][:,10] = 20.
    alt = dict(options=r['options'].copy(),lead=9)
    alt['options'][:,0] = 1.
    limits = np.array([[.08]*5,[-2.]*5,[2.]*5])
    args = np.zeros(5),limits,np.full(5,.04),np.linspace(-.04,.04,5)
    a,b = [shared.command(item,*args)[0] for item in (r,alt)]
    np.testing.assert_array_equal(a[:5],b[:5])
    assert np.max(abs(a))<=.8 and np.max(abs(b))<=.8
