import numpy as np
from scripts.continual import center_memory as c,center_memory_score as grader


def test_post_action_closest_point_interpolates_between_measured_ticks():
    pose = np.zeros((1,12,6))
    pose[:,:,:3] = [.015,-1.53,1.]
    error = c.observed(pose,[0.,1.,1.5/60,0.,-4.,0.],6)
    np.testing.assert_allclose(error,[[-.015,0.,-4.905*(.5/60)**2]],atol=1.e-10)


def test_rank_one_update_matches_refit_and_leaves_unplayed_maps_alone():
    rng = np.random.default_rng(117)
    f = rng.normal(0.,.06,(10,6))+[0.,1.1,.3,-.1,-4.,.1]
    offset = rng.normal(0.,.05,(10,4,3))
    paid = rng.random((10,4))<.4
    p = c.Player(f[:-1],offset[:-1],paid[:-1],'online')
    before = p.predict(f)[1]
    p.update(f[-1],2,paid[-1,2],offset[-1,2])
    after = p.predict(f)[1]
    full = c.Player(f,offset,paid,'online').predict(f)[1]
    np.testing.assert_allclose(after[:,2],full[:,2],atol=1.e-10)
    np.testing.assert_array_equal(after[:,[0,1,3]],before[:,[0,1,3]])
    p.reset()
    np.testing.assert_allclose(p.predict(f)[1],before)


def test_early_decisions_do_not_see_future_results():
    rng = np.random.default_rng(932)
    f = rng.normal(0.,.06,(10,6))+[0.,1.1,.3,-.1,-4.,.1]
    error = rng.normal(0.,.05,(10,4,3))
    y = rng.random((10,4,3))<.4
    def play():
        return grader.play(f,error,y,np.arange(10),np.arange(4),np.arange(4,10),'online')[2]
    initial = play()
    y[6:] = ~y[6:]
    error[6:] *= -1
    assert play()[:3]==initial[:3]
