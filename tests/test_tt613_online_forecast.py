import numpy as np

from scripts.experimental.tt613_online_forecast import Memory, H, Player


def test_history_changes_confidence_in_opposite_directions_on_paid_and_fault():
    credit = np.zeros((H,5))
    credit[0] = .3
    credit[1] = -.3
    forecasts = np.array([[1.]*5,[-1.]*5])
    for role in ("carry","reset","frozen"):
        paid = Memory(role)
        miss = Memory(role)
        np.testing.assert_array_equal(paid.combine(forecasts),np.zeros(5))
        paid.update(credit,True)
        miss.update(credit,False)
        if role=="frozen":
            assert paid.state()==Memory(role).state()==miss.state()
        else:
            assert np.all(paid.combine(forecasts)>0)
            assert np.all(miss.combine(forecasts)<0)
            assert Memory(role,paid.state()).state()==paid.state()


def test_unoffered_serve_and_unobserved_attempt_never_update_memory():
    actor = Player.__new__(Player)
    actor.waiting = False
    actor.active = None
    actor.updates = []
    actor.window = []
    actor.tick = 10
    actor.memory = Memory("carry")
    actor.hear([1])
    assert not actor.waiting and not actor.updates
    actor.hear([-1,1])
    assert actor.updates[-1]["legal"] and actor.memory.n==0
    actor.active = dict(trace=np.zeros((H,5)),count=1,start=10)
    actor.hear([-1,1])
    assert actor.memory.n==1 and actor.memory.wins==1
