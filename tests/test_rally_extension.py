import json

import numpy as np
import pytest

from scripts.continual import rally_extension as movement
from scripts.continual import rally_extension_live as player
from scripts.continual import rally_extension_score as audit


def test_separate_reversal_times_and_exact_arrival():
    z = np.array([1.64, .12, -1.15, .16, .44, -.038, -.025, -.024, -.02, .018, 32.])
    start = np.array([.61, -.37, -1.28, .8, .05])
    v = np.array([.032, .019, .007, -.01, .015])
    path = movement.curve(z, start, v, 46)
    np.testing.assert_array_equal(path[0], start)
    np.testing.assert_allclose(path[32], z[:5], atol=1.e-12)
    np.testing.assert_allclose(np.diff(path[31:34], axis=0), np.tile(z[5:10], (2, 1)), atol=1.e-12)
    assert np.ptp(movement.SPAN) > 5.


def test_late_correction_does_not_change_the_past():
    z = np.array([-1.75, .12, -1.24, .08, -1.89, .024, -.026, -.03, -.028, -.009, 31.])
    path = movement.curve(z, np.zeros(5), np.zeros(5), 46)
    fresh = z.copy()
    fresh[1] -= .04
    fresh[10] += 1.
    changed = movement.correct(path, 21, fresh)
    np.testing.assert_array_equal(changed[:22], path[:22])
    np.testing.assert_allclose(changed[32], fresh[:5], atol=1.e-12)
    assert not np.array_equal(changed[22:32], path[22:32])
    np.testing.assert_array_equal(movement.correct(path, 30, fresh), path)


def test_optical_gate_and_read_order():
    assert not player.use(None)
    assert not player.use((.2, 1.10))
    assert not player.use((.2, 1.16))
    assert player.use((.2, 1.17))
    limits = np.array(audit.read(audit.CUTS)['limits'])
    x = np.array([0., -1.4, -1.2, .8, -.7])
    u = np.zeros(5)
    a = player.High(player.load(), x, x, u, limits, (.2, 1.17))
    with pytest.raises(ValueError):
        a.command(None, u, x, x)
    for k in range(8):
        assert max(abs(a.prepare(k == 6, None))) <= .8
    assert a.cue([-.2, 1., .45]) == 'high_rejoin'
    with pytest.raises(ValueError):
        a.prepare(False, None)


def test_practice_and_confirmation_audit():
    data = json.loads(audit.REPORT.read_bytes())
    assert audit.pins(data['pins']) == data['pins']
    for panel, count in [('909', 159), ('914', 113), ('1102', 115)]:
        summary = data['panels'][panel]['scores']
        assert summary['base']['n'] == count
        for s in summary.values():
            assert s['legal'][0] == summary['base']['legal'][0]+s['gains']-s['displaced']
            assert s['stable'] == summary['base']['stable']+s['stable_gains']-s['stable_lost']
            assert s['central'][1]+sum(x[1] for x in s['sides']) == count
            assert len(s['axes']['measured']['jerk_per_speed']) == 5
    assert data['panels']['1102']['verified'] == len(audit.test.ROLES)*115
