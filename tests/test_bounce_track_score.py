import pytest

from scripts.bouncing.adaptive_clock import Adaptive
from scripts.bouncing.jitter_score import sequence
from scripts.bouncing.track_score import report


def rows(delay,static=False):
    result = []
    for i in range(100):
        t = i/20+delay
        d = t%.4
        h = 0 if static else 4.905*d*(.4-d)
        p = [300,260-600*h,12.]
        result.append(dict(stamp=t,mode="auto",fast=False,ball=p))
    return result


def test_independent_reversals_at_different_capture_times():
    score = report(dict(table=rows(0.),arm=rows(.015)))
    assert score["matching_reversals"] == 12
    assert score["reversal_disagreement_ms"] == [0.,0.]
    assert score["paired_heights"] > 50
    assert score["height_disagreement_mm"] == [0.,0.]


def test_no_agreement_from_stationary_view_or_absence():
    for arm in [rows(.01,static=True),[]]:
        score = report(dict(table=rows(0.),arm=arm))
        assert score["matching_reversals"] == 0
        assert score["height_disagreement_mm"] is None
    with pytest.raises(ValueError):
        report(dict(table=rows(0.)[::-1],arm=[]))


def test_selector_uses_previous_residuals_only():
    for variable in (True,False):
        tracker = Adaptive()
        choices = []
        for _,t,ball,_ in sequence(20544,.38,variable,200):
            prior = tracker.preference
            selected,_,_ = tracker.observe(t,ball)
            assert selected == int(prior>0)
            choices.append(selected)
        assert (sum(choices[-50:])<25) == variable
