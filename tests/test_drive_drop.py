import numpy as np
from scripts.continual import drive_drop as motor,drive_drop_score as score


def test_belief_learns_from_motion_without_a_reward():
    init = np.zeros(5)
    lim = np.array([[.08]*5,[-1.]*5,[1.]*5])
    issued = np.tile([.3,-.3,.3,-.3,.3],(14,1))
    q = np.roll(np.cumsum(.08*issued*.7,0),1,0)
    q[0] = init
    belief = motor.learn(init,lim,q,issued)
    np.testing.assert_allclose(belief.sum(0),1.)
    np.testing.assert_allclose(motor.GRID[belief.argmax(0)],.7)


def test_first_requested_increment_transfers_before_feedback():
    prior = np.zeros((len(motor.GRID),5))
    prior[2,:] = 1.
    for role in motor.ROLES:
        adapter = motor.Adapter(role,prior)
        adapter.start(np.zeros(5))
        request,belief = adapter.command(np.zeros(5),np.ones(5)*4.)
        assert np.all(request==(5 if role in ('online','frozen') else 4))
        request,_ = adapter.command(np.zeros(5),np.ones(5)*8.)
        assert abs(request).max()<=8


def test_updated_wins_separate_from_frozen_and_displaced():
    def report(values):
        rows = [{k:dict(flights=x if k in ('online','frozen') else 2,error=0 if k=='online' else 1)
                 for k in motor.ROLES} for x in values]
        return score.summarize(rows)
    a = report([4,4,4,4])
    assert a['transfer'] and not a['updates'] and not a['passed']
    assert not report([7,6,2,2])['transfer']
