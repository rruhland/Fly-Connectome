import pytest

from scripts.experimental.tt464_opponent_reliability import stats


def test_reliability_weights_actual_legal_returns_and_tracks_absent_feeds():
    result = stats([
        dict(exposure="compact", legal=0, answered=0, no_feed=True),
        dict(exposure="compact", legal=1, answered=0, no_feed=False),
        dict(exposure="lateral", legal=9, answered=9, no_feed=False),
    ])
    assert (result["games"], result["legal"], result["missed"], result["no_feeds"]) == (3,10,1,1)
    assert result["rate"] == pytest.approx(.9)


def test_perfect_small_sample_still_has_uncertainty():
    result = stats([dict(exposure="lateral", legal=10, answered=10, no_feed=False)])
    assert 0 < result["per_shot_wilson_interval"][0] < 1
    assert result["per_shot_wilson_interval"][1] == pytest.approx(1)
