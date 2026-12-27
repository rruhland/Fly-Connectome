import numpy as np
import pytest

from scripts.continual import preparation_arc as arc
from scripts.continual import preparation_effect_score as score


def mark(t, z, v):
    return dict(t=t, z=z, vz=v, y=1.4 + .11*t-.2*z)


def test_apparent_drift_cancels_linear_view_shear():
    a = [mark(.04, .09, 1), mark(.08, .12, .6), mark(.12, .14, .2),
         mark(.16, .13, -.2), mark(.20, .11, -.6), mark(.24, .07, -1)]
    assert arc.lateral(a) == pytest.approx(.11)
    assert arc.observe(a) == [None, None]
    v = arc.observe([None, mark(.01, .01, -.5), *a, mark(.25, .08, .5)])
    assert v[0] == pytest.approx(.11)
    assert v[1] is None


def test_gaps_do_not_create_new_evidence():
    assert arc.observe([None]*5) == [None, None]
    a = [mark(.01, .02, -1), mark(.04, .05, 1), mark(.12, .09, .1), mark(.25, .05, -.6)]
    assert arc.observe(a) == [None, None]
    assert score.trimmed([]) is None
    assert np.isclose(score.trimmed([-1000, *range(6), 990]), 2.5)


def test_gain_uses_supported_pairs_only():
    def row(m, v):
        return dict(mode=m, group=0, seed=1, drift=[v])
    a, b = row('positive', .1), row('negative', .2)
    r = score.response([(a, b), (row('positive', None), b)], 0)
    assert r['overall'] == pytest.approx(-.1/2.4)
    assert len(r['values']) == 1
    assert r['omit'][0] is None
