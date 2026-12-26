"""CL1436 passive two-peak measurements."""
import pytest

from scripts.continual import second_peak as review


def marks(gaps):
    return [([320., 350.-20*(h+1.3), 20.], [320., 350., 76.]) for h in gaps]


PREFIX = [12.]*6 + [11., 9., 6., 1., .1, 1., 2., 3., 2., 1., 0.]


def test_second_peak_needs_decline_and_stick_is_masked():
    for tail in ([0.]*6, [.3, .4, .7], [.1, .05, .01]):
        value = review.observe(marks(PREFIX + tail), .048)
        assert value['first'] == pytest.approx(.5)
        assert 'second' not in value


def test_two_heights_and_sign_uncertainty():
    value = review.observe(marks(PREFIX + [.5, .75, .45]), .048)
    assert value['second'] == pytest.approx(.5)
    assert value['peak2'] == len(PREFIX) + 1
    assert value['limits'][0] < 0 < value['limits'][1]
    assert review.sensitivity(12., 3., .29, .048) is None
    assert review.sensitivity(12., 3., 2., .048)[0] > 0


def test_predict_before_updating_masked_history():
    sequence = [dict(first=.54, second=.44), dict(first=.54), dict(first=.61, second=.71), {}]
    a, b, c, d = review.forecast(sequence)
    assert a['prior'] == 0 and a['latest'] == .54
    assert b['prior'] == c['prior'] == 1
    assert b['latest'] == c['latest'] == .44
    assert d['latest'] == .71 and d['pooled'] == pytest.approx(.575)
    assert d['current'] == review.passive_view.PRIOR
