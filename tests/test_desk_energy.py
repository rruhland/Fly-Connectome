from dataclasses import replace
import json

import numpy as np
import pytest

from scripts.continual import desk_energy as d


@pytest.mark.parametrize('gap,speed', [(20, 1.), (17, 1.), (38, 1.), (32, -.1), (12, -.2)])
def test_profiled_bounds_include_clearance_and_speed(gap, speed):
    x = np.arange(7)*13.
    y = gap+speed*x
    best = d.residual(x, y)
    # Check the constrained quadratic against a fine numerical scan.
    c = np.linspace(18., 34., 16001)[:, None]
    v = np.maximum(0., np.sum((y-c)*x, axis=1, keepdims=True)/np.sum(x*x))
    reference = np.sqrt(np.min(np.mean((y-c-v*x)**2, axis=1)))
    assert best == pytest.approx(reference, abs=.0001)


def test_known_impact_and_missing_observation():
    t = np.arange(-3, 4)*33.28
    y = 26+1.5*np.maximum(-t, .62*t)-.004905*t**2
    frames = [d.eye.Mark(200+a, 215+a, b/20, 0.) for a, b in zip(t, y)]
    readings = [(0., 0.), (500., 0.)]
    outcomes = d.analyze(frames, readings)
    assert outcomes[1] is None
    for clock in d.CLOCKS:
        scores = outcomes[0]['scores'][clock]['rigid']
        assert scores[d.LEVELS.index(.62)] < 1e-10
        assert scores[d.LEVELS.index(.84)] > 3.
    frames[-1] = replace(frames[-1], gap=None)
    assert d.analyze(frames, readings)[0]['scores'] is None


def test_calibration_omits_all_history_of_test_installation():
    def row(group, score):
        values = {k: {'stress': [score]*len(d.LEVELS)} for k in d.CLOCKS}
        return dict(group=group, level=.62, contacts=1, points=[dict(scores=values)])
    base = [row(0, 100), row(0, 123), row(1, 3), row(2, 2), row(3, 1)]
    assert d.calibrate(base, 0, 'stress', omit=0) == 3


def test_reference_counts_and_level_ambiguity():
    data = json.loads((d.ROOT/'results.json').read_bytes())
    stats = d.summarize(data['samples'])
    assert stats['first']['stress']['desk']['both']['n'] == 7
    assert stats['second']['stress']['desk']['both']['both'] == 3
    assert json.loads(json.dumps(stats)) == data['stats']
