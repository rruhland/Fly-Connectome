import numpy as np
import pytest

from scripts.continual import flight_bias as model


def test_practice_ignores_constant_bias():
    data = [[{'x': v, 'y': 2*v+offset} for v in (-.05, 0., .05)] for offset in [1., -8.]]
    a, n = model.slope(data)
    assert n == 6
    for batch in data:
        for r in batch:
            r['y'] += 5.
    assert model.slope(data)[0] == pytest.approx(a)


def test_prediction_before_observing_outcome():
    rows = [{'x': .05, 'y': None}, {'x': None, 'y': -.03}, {'x': .01, 'y': .1}]
    a = list(model.forecast(rows, .8, -.04))
    assert a[0]['pred']['both'] == pytest.approx(.04)
    assert a[1]['pred']['residual'] == 0.
    assert a[2]['pred']['residual'] == pytest.approx(-.015)
    rows[2]['y'] *= -1
    b = list(model.forecast(rows, .8, -.04))
    assert [z['pred'] for z in a] == [z['pred'] for z in b]


def test_descent_freezes_below_half_and_ignores_later_ascent():
    samples = [dict(t=i/25, vz=v, z=z, y=.04*i/25) for i, (v, z) in enumerate([
        (0., .25), (-.3, .24), (-.6, .21), (-1.1, .13)])]
    assert model.descent(samples) == pytest.approx((.04, .12))
    samples.append(dict(t=.16, vz=.32, y=.12, z=.15))
    assert model.descent(samples) == pytest.approx((.04, .12))
    assert model.descent(samples[:2]) == (None, None)
