from types import SimpleNamespace
import numpy as np

from scripts.experimental import tt526_online_return as trial


def test_equal_initial_model_defaults_to_stock_and_tickets_are_shared():
    a, b = trial.Memory(), trial.Memory()
    for k in range(3):
        assert a.choice(k, 0)[0] == b.choice(k, 0)[0] == 0
        for n in range(1, 32):
            d = trial.ticket(6, 0, n)
            assert a.choice(k, d)[0] == b.choice(k, d)[0] == d


def test_only_real_chosen_reward_changes_same_context_and_backoff_is_bounded():
    a = trial.Memory()
    for _ in range(4):
        a.reward(0, 1, True)
    assert a.choice(0, 0)[0] == 1
    assert a.choice(2, 0)[0] == 0
    for _ in range(12):
        a.reward(0, 0, True)
    assert a.choice(0, 0)[0] == 0
    assert int(a.table.sum()) == 16
    assert np.all(trial.Memory().table == 0)


def subject():
    t = trial.Live.__new__(trial.Live)
    t.memory=trial.Memory();t.train=True
    t.entered={1:dict(context=0,arm=2,chosen_t=20,settled=None,legal=None)}
    t.far=0;t.paid=0;t.active=1
    t.direct=SimpleNamespace(enabled=False)
    t.pace=SimpleNamespace(enabled=True)
    return t


def test_public_reward_settles_legal_winner_before_any_answer():
    a = subject()
    a.referee('legal_return', -1, 23)
    assert not a.memory.table.sum()
    a.referee('legal_return', 1, 52)
    assert a.memory.table[0,2,1] == 1
    assert a.entered[1]['settled'] == 52
    a.referee('point', -1, 95)
    assert int(a.memory.table.sum()) == 1


def test_public_no_feed_or_unresolved_attempt_is_not_an_arm_fault():
    a=subject()
    a.referee('point', -1, 50)
    assert not a.memory.table.sum()
    a=subject()
    a.referee('legal_return', -1, 23)
    a.referee('point', -1, 50)
    assert a.memory.table[0,2,0] == 1
    assert not a.entered[1]['legal']


def test_phase_eligibility_prediction_matches_original_causal_phase_increment():
    phase=trial.C.servo.phase.CheapControls()
    q=np.zeros(6);x=np.array([.2,-.67,1.,0.,-3.,.3])
    for frame in (None, None, x, x, None, x, x, x, x, None, None, x):
        predicted=trial.phase_on_this_clock(phase,frame)
        _,age,_=phase.observe(frame,q,q)
        assert age==predicted
