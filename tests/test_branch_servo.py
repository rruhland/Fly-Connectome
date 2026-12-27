"""CL1917. Check public replay, response and the matched comparisons."""
import json

import numpy as np

from scripts.continual import branch_servo as policy, branch_servo_score as score
from scripts.continual import branch_servo_exchange as run


def test_damped_bounds_and_free_components():
    j = np.eye(5)
    err = np.array([1., -.3, 2., -.2, .01])
    d = policy.bounded(j, err, np.full(5, -.15), np.full(5, .2))
    np.testing.assert_allclose(d, [.2, -.15, .2, -.15, .01/(1.+.028**2)])


def test_gain_tracks_observed_response():
    q = np.zeros(5)
    speed = np.linspace(.2, .9, 5)
    rows = []
    for j in range(32):
        ref = np.full(5, (-1.)**j)
        q = q+(ref-q)*speed
        rows.append([False, None, q, ref])
    np.testing.assert_allclose(policy.response([rows]), speed, atol=.001)


def test_visibility_gate_and_bounce_memory():
    f = policy.Arrival(-1.35)
    assert f.read(None) is None and f.read([0., 1., 1., 0., -.85, 0.]) is None
    assert f.read([0., .1, 1., 0., -4., -.3])[2] > 0 and f.falling and not f.bounced
    assert f.read([0., -.5, .87, 0., -4., 1.])[2] > 0 and f.bounced
    assert f.read([0., -1.55, .9, 0., -4., -1.]) is None


def test_step_on_requested_leg_only():
    for leg in (2, 3):
        log = []
        adjust = run.shifted(lambda card, j: (-.25, 1., 0.), 3, -15, log)
        actual = adjust({}, leg)
        assert len(log) == int(leg == 3)
        assert actual[0] == (-.265 if leg == 3 else -.25)


def test_reissue_all_commands_and_check_receipts():
    baseline = json.loads(score.REPORT.read_text())
    assert all(score.digest(k) == h for k, h in baseline['pins'].items())
    actual = score.audit(set())
    assert actual['rows'] == baseline['rows']
    assert actual['reissued'] == baseline['reissued']
    assert all(r['win'] for r in actual['rows'] if r['amount'] == 0)


def test_late_feedback_matters_to_commands():
    rows = run.read(run.OUT)['rows']
    for b in (False, True):
        full, first = [next(r for r in rows if r['mode'] == role and r['amount'] == 20
                            and r['alternate'] == b) for role in ('full', 'first')]
        k = score.first_change(full['actions'], first['actions'])
        assert full['read'] < k < 60
        assert full['obs'][:k+1] == first['obs'][:k+1]
        assert full['log'][0] == first['log'][0]
        assert all(z[1] == first['log'][0][1] for z in first['log'])
        assert full['log'][-1][1] != full['log'][0][1]
