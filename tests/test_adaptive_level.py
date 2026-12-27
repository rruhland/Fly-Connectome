import json

import numpy as np
import pytest

from scripts.continual import adaptive_level as level
from scripts.continual import adaptive_level_score as verify
from scripts.continual import grip_control


@pytest.mark.parametrize("mode,direction", list(level.MODES.items()))
def test_level_retains_previous_estimate_without_slope(mode, direction):
    x = level.Level(mode)
    assert x.shift == 0 and x.n == 0
    x.update(-20*x.rate)
    assert x.shift == pytest.approx(.8*direction)
    x.update(None)
    assert x.n == 1 and x.shift == pytest.approx(.8*direction)
    for _ in range(20):
        old = x.shift
        x.update(-20*x.rate)
        assert abs(x.shift-old) <= .8
    assert x.shift == pytest.approx(1.5*direction)


def test_grip_offset_bounds_during_reversals():
    s = 0.
    for wanted in np.repeat([5, -5, 1, 0], 4):
        now = grip_control.correction(s, wanted)
        assert abs(now) <= 1.5 and abs(now-s) <= .800001
        s = now
    assert s == 0


@pytest.mark.parametrize('g', range(4))
def test_causal_setup_replay(g):
    opening = None
    for run, mode in [(level, k) for k in level.MODES]+[(grip_control, k) for k in ('grip', 'wrong')]:
        rows = verify.read(run.path(g, mode))
        (verify.audit if run is level else run.audit)(rows, mode)
        assert not any(t['started'] for t in rows[-1]['trace'])
        assert rows[0]['cue']['shift'] == 0.
        if opening is None:
            opening = rows[0]['trace']
        assert rows[0]['trace'] == opening
        assert np.max(np.abs(np.diff([r['cue']['shift'] for r in rows]))) <= .800001
        assert len(json.loads((run.ROOT/f'check-{g}.json').read_bytes())['rows']) == len(rows) == 7
