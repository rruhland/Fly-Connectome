import numpy as np

from scripts.experimental.tt151_motor_consolidation import experiences, observation


def note(tick, y, votes):
    return dict(
        tick=tick,
        p=[0.0, y, 1.0],
        legal_trials=votes,
        robust=votes,
        chosen="earned" if votes else None,
    )


def test_future_search_result_cannot_change_risk_input():
    prefix = [note(4, -0.53, 0), note(8, -0.93, 1)]
    later = note(12, -1.01, 12)
    np.testing.assert_array_equal(observation(prefix), observation(prefix + [later]))


def test_one_label_per_real_receive_and_no_initial_free_arm_reward():
    searches = [note(6, -0.8, 1), note(10, -0.94, 2), note(18, -0.93, 0)]
    events = [
        dict(kind="legal_return", side=s, step=t)
        for s, t in [(1, 2), (-1, 5), (1, 13), (-1, 17)]
    ]
    row = dict(
        searches=searches,
        events=events + [dict(kind="point", step=21)],
        score=dict(learner=1),
    )
    [(success, paid), (failure, lost)] = list(experiences(row))
    assert paid and not lost
    np.testing.assert_array_equal(success, observation(searches[:2]))
    np.testing.assert_array_equal(failure, observation(searches[2:]))
    row["events"] = events[:-1] + [dict(kind="point", step=21)]
    assert len(list(experiences(row))) == 1
