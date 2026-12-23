"""Offline read scheduling, causal clock replay and matched history."""
import numpy as np
import pytest

from scripts.bouncing.slot_audit import accuracy, playback
from scripts.bouncing.slot_score import Comparison
from scripts.continual.bounce_arrival import arrival
from scripts.continual.bounce_slot import forecast, slot


def test_rare_extra_tick_is_predicted_without_the_next_stamp():
    for n,period in ((8,.048),(13,.032)):
        stamps = np.cumsum([0.,period+.016]+[period]*(n-1))
        assert forecast(stamps,paced=True)==pytest.approx(period+.016)
        assert forecast(stamps[:-1],paced=True)==pytest.approx(period)
        if n==8:
            assert forecast(np.r_[stamps,stamps[-1]+period],paced=True)==pytest.approx(.064)
        else:
            assert forecast(stamps[:-1])==pytest.approx(.048)


def test_unknown_clock_and_missing_feedback_retain_existing_fallback():
    gaps = np.full(24,.048)
    gaps[3] = .09
    stamps = np.cumsum(gaps)
    assert forecast(stamps,paced=True) is None
    rows = [[t,t+.005,True] for t in stamps]
    now = stamps[-1]+.011
    assert slot(now,rows,method="paced")==arrival(now,rows)
    assert slot(now,rows[:3]) is None
    assert slot(now+.070,rows) is None
    rows[-1][2] = False
    assert slot(now,rows) is None
    rows[-1] = [stamps[-1],now+.001,True]
    assert slot(now,rows) is None


def test_fallback_does_not_induce_a_clock_on_irregular_streams():
    stamps = np.cumsum([.033,.025,.041]*9)
    rows = [[t,t+.005,True] for t in stamps]
    assert forecast(stamps,paced=True) is None
    assert slot(stamps[-1]+.006,rows,method="paced") is None


def test_replay_scores_every_frame_and_accounts_for_read_duration():
    stamps = np.cumsum(([.064]+[.048]*7)*20)
    costs = np.full_like(stamps,.005)
    score = accuracy(stamps,"paced")
    assert score["correct"]==score["long"]==16
    assert score["false"]==0
    result = playback(stamps,costs,[.010,.012],"paced")
    assert result["n"]==128
    assert result["max_gap_ms"]<=44.
    assert result["mean_ms"]<playback(stamps,costs,[.010,.012],"prior")["mean_ms"]
    with pytest.raises(ValueError):
        playback(stamps,costs,[.016],"paced")
    costs[7] = .090
    with pytest.raises(ValueError):
        playback(stamps,costs,[.010],"paced")


def test_controls_evolve_independently_and_checks_fork_before_each_draw():
    for study in ("controls30","check30"):
        study_arm = Comparison({},False,study)
        memory = dict(prior=4,relative=2)
        weights = dict(prior=.7,relative=.3)
        study_arm.history(memory,weights)
        assert memory["relative"]==(4 if study=="check30" else 2)
        assert weights["relative"]==(.7 if study=="check30" else .3)


def test_only_matched_replays_can_supply_a_simulated_release_height():
    for study,scenes in (("fixed20",None),("fixed30",[]),("controls20",[[1,2,3]])):
        with pytest.raises(ValueError,match="release panel"):
            Comparison({},False,study,scenes=scenes)
    panel = Comparison({},True,"fixed30",scenes=[[1,2,3]])
    assert next(panel.source["prior"])==next(panel.source["relative"])
