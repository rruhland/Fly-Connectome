import json
import shutil
import subprocess

import numpy as np
import pytest

from scripts.continual import real_envelope as audit


def test_resolved_onset_needs_signed_confirmation_and_valid_clock():
    t = np.arange(5.) * 33
    u = np.array([-.09, -.4, -.4, -.4, -.4])
    q = np.array([0., -.1, -.36, -.38, -.39])
    assert audit.onset(t, u, q) == 33
    assert audit.onset(t, u, -q) is None
    assert audit.onset(t[:3], u[:3], q[:3]) is None
    assert audit.onset(t, u + [0, 0, .4, 0, 0], q) is None
    assert audit.onset(t + [0, 0, 0, 30, 30], u, q) is None


def test_unwind_is_measured_from_the_read_selecting_the_change():
    u = np.array([-.5, -.4, -.2, -.4, -.1])
    q = np.array([0., 0., -.1, -.2, -.4])
    assert audit.unwind(u, q) == pytest.approx(-.3)
    assert audit.unwind(u[:-1], q[:-1]) is None
    assert audit.unwind(-u, -q) is None


def test_bounds_do_not_include_initial_jump_or_join_attempts():
    t = np.array([0., 34., 67.])
    u = np.array([[-5, -10, -11], [-9, -10, -8], [-9, -2, -8]]) * audit.STEP
    r = audit.Trace(t, u, np.zeros_like(u))
    s = audit.envelope([r, r])
    assert s['subsequent_intervals'] == 4
    assert s['later_step_counts'] == dict(low=[-4, 0, 0], high=[0, 8, 3])
    assert s['any_negative_over_four'] == 0
    assert s['mixed_sign'] == s['any_eight'] == 2


def test_response_cannot_affect_the_read_that_selected_a_write():
    u = np.zeros((15, 3))
    u[3:] = [1., 2., 3.]
    v = audit.response(u, np.array([[1., 2.], [2., 2.], [1., 4.]]))
    assert not np.any(v[:4])
    np.testing.assert_allclose(v[4], [.02, .08, .03])
    np.testing.assert_allclose(v[-1], u[-1])


def test_public_reproduction():
    if not shutil.which('git') or subprocess.run(
            ['git', 'cat-file', '-e', audit.PUBLIC], cwd=audit.ROOT, capture_output=True).returncode:
        pytest.skip('Public Desk 65 object unavailable')
    result = audit.analyze()
    real = result['r8']
    assert (real['envelope']['reads'], real['writes']) == (205, 161)
    assert real['timing']['shoulder']['onset_ms']['n'] == 7
    assert real['hold56']['reversals'] == 2 and result['replay']['hold56']['reversals'] == 0
    assert result['cl736']['checked_unperturbed'] == 48
    assert result['cl736']['roles']['early']['envelope']['any_negative_over_four'] == 548
    assert json.loads(json.dumps(result, allow_nan=False)) == json.loads(audit.OUT.read_text())
