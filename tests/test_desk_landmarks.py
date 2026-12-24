import json
import subprocess

import pytest

from scripts.continual import desk_landmarks as study


def detection(i, gap, dx=0, *, read=None):
    frame = .032*i
    # The face moves, and the measured ball radius doubles after activation.
    face = [i, 100, 35]
    ball = None if gap is None else [i+10*dx, 100-10*gap, 10 if i < 0 else 20]
    gate = dict(stamp=frame, read=frame+.01 if read is None else read, verified=i >= 0)
    return dict(gate=gate, face=face, ball=ball)


def test_pair_needs_confirmation_and_uses_held_scale():
    held = [detection(i, 10) for i in range(-5, 0)]
    falling = [detection(0, 5), detection(1, 2, -1), detection(2, 6),
               detection(3, 3, 1.5, read=.14), detection(4, 5, read=.14)]
    d = held+falling
    assert study.sim_landmarks(d[:-1]) is None
    assert study.sim_landmarks(d[1:]) is None
    assert study.sim_landmarks(d, limit=3) is None
    assert study.sim_landmarks(d) == pytest.approx(dict(
        first_ms=22, second_ms=86, interval_ms=64, read_interval_ms=98, drift_r=2.5, rise_r=4))


def test_missing_frame_between_low_and_neighbor():
    marks = [study.Mark(32*i, 32*i+8, gap, 0) for i, gap in enumerate([5, 2, None, 6, 3, 5])]
    assert study.landmarks(marks)['interval_ms'] == 96
    assert study.landmarks(marks, adjacent=True) is None


def test_missing_rise_resets_differences_and_uses_read_time():
    d = [detection(i, gap) for i, gap in enumerate([3, 2, 3, 4, 5, 6])]
    first, second = study.first_rises(d)
    assert first[0] == 2 and first[1] == d[2]['gate']['read']
    assert second == d[3]['gate']['read']
    first, second = study.first_rises(d, hide=2)
    assert first[0] == 4 and second == d[5]['gate']['read']
    d[3]['gate']['stamp'] = .15
    assert study.first_rises(d[:4])[1] is None


def test_pinned_audit():
    if subprocess.run(['git', 'cat-file', '-e', study.DESK], capture_output=True).returncode:
        pytest.skip('Pinned public Desk 65 git object unavailable')
    results = study.report()
    assert json.loads((study.ROOT/'results.json').read_text()) == results
    base = results['comparisons']['3.8']
    assert (base['desk']['pairs'], base['simulated']['pairs']) == (8, 72)
    assert (base['shorter'], base['farther']) == (5, 6)
    assert results['desk']['51']['interval_ms'] == pytest.approx(191.93)
    assert results['desk']['52']['drift_r'] == pytest.approx(3.583)
    assert results['sensitivity']['low']['first'][1]['by100'] == 4
