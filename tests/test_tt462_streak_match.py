import pytest

from scripts.experimental.tt462_streak_match import PointCounter


def landing(side, time):
    return dict(kind="legal_return", side=side, time=time)


def test_twentieth_winner_and_twenty_first_return_on_next_serve():
    prior = PointCounter(19)
    prior.observe([landing(1, 0), landing(-1, 1), landing(1, 2)])
    prior.observe([dict(kind="point", winner=1, time=3)])
    assert prior.finish()["reason"] == "opponent_miss"
    assert prior.count == 20

    next_point = PointCounter(prior.count)
    next_point.observe([landing(1, 0), landing(-1, 1)])
    assert next_point.count == 20
    next_point.observe([landing(1, 2)])
    assert next_point.count == 21
    next_point.observe([landing(-1, 3), dict(kind="point", winner=-1, time=4),
                        dict(kind="separation", time=4)])
    assert next_point.finish()["reason"] == "arm_fault"
    assert next_point.finish()["counted_times"] == [2]


@pytest.mark.parametrize("ending,reason", [
    (dict(kind="point", winner=1), "no_playable_feed"),
    (dict(kind="let"), "let"),
])
def test_no_delivery_carries_score_neutrally(ending, reason):
    counter = PointCounter(20)
    counter.observe([landing(1, 0), ending])
    assert counter.finish()["reason"] == reason
    assert counter.count == 20


def test_truncation_cannot_end_a_scored_streak():
    counter = PointCounter(20)
    counter.observe([landing(1, 0), landing(-1, 1), dict(kind="timeout")])
    with pytest.raises(ValueError, match="Unresolved"):
        counter.finish()
