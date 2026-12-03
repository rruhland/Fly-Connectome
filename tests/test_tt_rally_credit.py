from scripts.experimental.tt_rally_credit import rally_outcomes, return_reward


def landing(side):
    return dict(kind="legal_return", side=side)


def test_winning_and_answered_shots_both_earn_full_credit():
    events = [landing(1), landing(-1), landing(1), landing(-1), landing(1),
              dict(kind="point", winner=1, reason="second_bounce")]
    first, last = rally_outcomes(events)
    assert [first["reward"], last["reward"]] == [1., 1.]
    assert first["powered"] and not first["won_on_return"]
    assert last["won_on_return"] and not last["powered"]
    assert rally_outcomes(events[:3])[0]["reward"] == 1.


def test_opponent_failure_before_a_playable_ball_does_not_teach_the_arm():
    assert rally_outcomes([landing(1), dict(kind="point", winner=1)]) == []
    assert return_reward(False, received=False) is None


def test_a_missed_offer_resolves_only_after_the_point():
    offered = [landing(-1)]
    assert rally_outcomes(offered + [dict(kind="timeout")])[0]["reward"] is None
    result = rally_outcomes(offered + [dict(kind="point", winner=-1)])[0]
    assert result["reward"] == 0. and not result["powered"] and not result["won_on_return"]
