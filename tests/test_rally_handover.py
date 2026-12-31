import json
from types import SimpleNamespace

import numpy as np

from scripts.continual import rally_handover_settle as move
from scripts.continual import rally_handover_score as score

HOME = np.array([-.02, -1.745, -1.69, 1.587, -.72])
LIMITS = np.tile(np.array([.086, -3., 3.])[:, None], (1, 5))
ZERO = np.zeros(5)
PACKET = np.array([.2, .34, 1.05, .15, -3.7, .7])


def waiting(variant='settle', hint=(.25, .98, .44)):
    def code(f):
        return np.r_[HOME, ZERO, f[2]*60]
    model = SimpleNamespace(low=SimpleNamespace(code=code), revise=None)
    arm = move.Turn(model, HOME, HOME, ZERO, LIMITS, hint, variant)
    if not arm.idle:
        for k in range(38):
            arm.prepare(k == 30, None)
    return arm


def test_unavailable_camera_leaves_ordinary_player_active():
    arm = waiting(hint=None)
    assert arm.idle
    assert arm.cue(np.array([.27, .90, .43, .15, -3.7, -.9])) == 'skip'
    command = np.arange(5)*.1
    np.testing.assert_array_equal(arm.command(None, command, HOME, HOME), command)


def test_new_clock_only_after_fresh_measurement(monkeypatch):
    arm = waiting()
    for k in range(2):
        arm.prepare(False, PACKET)
    assert arm.cue(np.array([.30, .7, .65, .1, -2., -2.])) == 'low'
    assert arm.original == 'rejoin' and arm.trigger == 2
    prior = arm.drive.copy()
    for k in range(2):
        np.testing.assert_array_equal(arm.command(None, ZERO, HOME, HOME), prior[k])
        assert arm.revised is None
    monkeypatch.setattr(move.prior, 'renew', lambda *_: np.array([.29, .90, .38, .1, -3.5, -.7]))
    arm.command(PACKET, ZERO, HOME, HOME)
    assert arm.revised == 2 and arm.after[2] == .38


def test_existing_narrow_keeps_its_motor():
    active = waiting()
    old = waiting('base')
    for k in range(2):
        np.testing.assert_array_equal(active.prepare(False, PACKET), old.prepare(False, PACKET))
    f = np.array([.30, .90, .46, .2, -3., -.79])
    assert active.cue(f) == old.cue(f) == active.original == 'low'
    assert active.trigger is None
    np.testing.assert_array_equal(active.drive, old.drive)


def test_delay_requires_clear_lateral_camera_evidence():
    strong = waiting(hint=(.2, 1.13, .46))
    weak = waiting(hint=(.05, 1.13, .46))
    assert weak.idle and strong.late
    for _ in range(27):
        strong.prepare(False, None)
    strong.prepare(False, np.array([.2, 1.35, .99, .1, -2., -1.3]))
    assert strong.bridge and strong.direction == 1
    assert np.max(np.abs(strong.last)) <= .65


def test_joint_audit_and_confirmation():
    report = json.loads(score.REPORT.read_bytes())
    assert score.pins(report['pins']) == report['pins']
    replay = report['interface']
    assert replay['opponent_miss'] > 0 and replay['paired_reads'] > 0
    for key, n in zip(('909', '914', '1979', '1102', '1970'), (159, 113, 135, 115, 123), strict=True):
        data = report['panels'][key]['settle']
        assert data['checks']['reissued'] == len(move.ROLES)*n
        baseline = data['scores']['base']
        for name, value in data['scores'].items():
            assert value['n'] == n
            assert sum(value[k]['n'] for k in ('left','center','right')) == n
            assert value['legal'][0] == baseline['legal'][0]+value['gains']-value['displaced']
            assert value['stable'] == baseline['stable']+value['stable_gains']-value['stable_lost']
            assert len(value['axes']['measured']['jerk_per_speed']) == 5
