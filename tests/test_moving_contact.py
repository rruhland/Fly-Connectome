import numpy as np
from scripts.continual import moving_contact_score as check


def test_goal_is_a_direction_of_velocity_change():
    v = np.array([.4,-3.5,.2])
    goal = check.run.request(-1,v)
    assert goal[0]<0 and goal[1]>0 and goal[2]>0
    np.testing.assert_allclose(np.linalg.norm(goal),1.)


def test_full_reissue_and_scoring():
    assert check.report()==check._read(check.ROOT/'results.json')
