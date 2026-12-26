"""Check CL1432 availability, units, timing intervention and historical inputs."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import opening_phase as tool, opening_phase_score as score


def test_low_requires_future_mark_before_the_read_that_confirms_it():
    marks = [score.eye.Mark(t-12., t, gap, 0.) for t,gap in
             [(0., 5.), (33., 2.), (66., 4.), (100., 1.), (133., 3.)]]
    assert not tool.lows(marks[:2])
    assert tool.lows(marks[:3]) == {'first':dict(stamp=21., confirmed=66.)}
    assert tool.lows(marks)['second'] == dict(stamp=88., confirmed=133.)


def test_no_backdating_writes_or_extrapolating_speed():
    t = np.arange(6)*33.
    u, z = 3*t, t*.05
    assert tool.sample(t, u, z, -1.) is None
    assert tool.sample(t, u, z, 0.)['target'] is None
    assert tool.sample(t, u, z, 12.)['speed'] is None
    assert tool.sample(t, u, z, 66.)['target'] == u[1]
    s = tool.sample(t, u, z, 70., t+8.)
    assert s['target'] == u[2] and s['acknowledged'] == u[1]
    assert s['encoder'] == pytest.approx(3.5)
    assert s['speed'] == pytest.approx(50.)


def test_direction_confirmation_and_first_lift_after_dip():
    t = np.arange(6)*33.
    u = np.array([-3., -5., -5., -3., 2., 4.])
    z = np.array([0., -1.2, -.9, -1.5, -2., -3.])
    assert tool.onset(t,u,z) == dict(start=99., confirmed=132., lift_after_dip=99.)
    assert tool.onset(t,-u,-z)['lift_after_dip'] is None


def test_fixed_command_convolution_matches_impulse_integration():
    rng = np.random.default_rng(1432)
    u = rng.normal(size=(7, 3))
    w = rng.normal(size=(3, 8))
    tape = [(33.*i, x, np.zeros(3)) for i,x in enumerate(u)]
    f = tool.analyze(tape, [], dict(model=w))['prefix']
    increments = np.diff(u, axis=0, prepend=np.zeros((1, 3)))
    changes = [np.convolve(du, impulse)[:6].sum() for du,impulse in zip(increments.T,w,strict=True)]
    assert f['model'] == pytest.approx(changes @ tool.LEVER)
    assert f['command'] == pytest.approx(u[5] @ tool.LEVER)


def test_timing_is_the_only_readout_change_and_reference_is_limited():
    calls = []
    class Motor:
        def propose(self, h, ratio, speed, body, origin, u, v, prior):
            calls.append((h, ratio, speed, body, origin, u, v, prior))
            return [7,7,7], .95
    result = tool.horizons(Motor(), .03, 2., [1.]*3, np.array([31.,30.,33.]), 10.)
    assert calls[0][1:] == calls[1][1:]
    assert calls[1][0] - calls[0][0] == pytest.approx(30*.22)
    assert result['following']['issued'] == [3.,4.,1.]
    assert result['following']['lift'] < 0.


def test_provenance_and_grading_are_separate():
    data = json.loads((score.ROOT/'results.json').read_text())
    for p, digest in data['pins'].items():
        assert sha256(Path(p).read_bytes()).hexdigest() == digest
    assert len(data['desk']) == 8 and all('grade' not in r for r in data['desk'])
    assert len(data['inactive']) == 4 and len(data['sim']) == 32
    for r in data['sim']:
        np.testing.assert_array_equal(r['first_counts'], r['pair']['following']['issued'])
    assert data['summary']['grade']['flips'] == 32
