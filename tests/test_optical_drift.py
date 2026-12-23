"""Synthetic public prefixes, independent of the renderer and study archives."""
from copy import deepcopy

import pytest

from scripts.continual.optical_drift import OpticalDrift


def sample(i, *, permit=True, linear=False, speed=.040):
    t = .04*i
    # Both image columns shift with apparent height. The wrist has a
    # different radius, horizontal origin and clock, with the opposite drift.
    v = 200 + (12*i if linear else 3*(i-2)**2)
    side = (330 + 1000*speed*t + .12*v, v, 20 if i < 0 else 31)
    wrist = (190 - 500*.030*t - .25*v, v, 10 if i < 0 else 19)
    gate = dict(stamp=t, read=t+.020, verified=i >= 0 and permit,
                continuity=[dict(began=0., broken=False), dict(began=.010, broken=False)])
    return dict(gate=gate, ball=side, wrist=dict(stamp=t+.010, ball=wrist))


def effect(n, label=None, preview=False):
    return dict(effect=dict(n=n, label=label, cue=dict(n=n) if preview else None,
                            request=dict(time=.5+.20)))


def incoming():
    tracker = OpticalDrift()
    for i in range(-5, 5):
        tracker.observe(sample(i))
    return tracker


def test_time_and_height_need_independent_evidence_on_both_views():
    d = OpticalDrift()
    for i in range(-5, 4):
        d.observe(sample(i))
        assert d.vx is d.vy is None
    last = sample(4)
    last['wrist'] = sample(3)['wrist']
    d.observe(last)
    assert d.vy == pytest.approx(.040)
    assert d.vx is None
    d.observe(sample(5))
    assert d.vx == pytest.approx(-.030)
    assert d.early_y is d.out_y is d.tilt is None


@pytest.mark.parametrize('options', [dict(permit=False), dict(linear=True)])
def test_unverified_or_collinear_history_produces_no_drift(options):
    d = OpticalDrift()
    for i in range(-5, 8):
        d.observe(sample(i, **options))
    assert d.vx is d.vy is None


def test_second_flight_uses_only_available_prefix_and_latches_once():
    d = incoming()
    d.read(effect(1, label=dict(incoming=-2., outgoing=1.)))
    d.observe(sample(5, speed=1.))
    d.read(effect(1, preview=True))
    d.observe(sample(6, speed=-.060))
    assert d.early_y is d.out_y is d.tilt is None
    fork = deepcopy(d)
    for branch, speed in [(d, -.060), (fork, .020)]:
        branch.observe(sample(7, speed=speed))
        assert branch.out_y is branch.tilt is None
        branch.observe(sample(8, speed=speed))
        assert branch.out_y is branch.tilt is None
        branch.read(effect(2, label=dict(incoming=-1., outgoing=1.)))
        assert branch.vx == pytest.approx(-.030)
        assert branch.vy == pytest.approx(.040)
    assert d.early_y == pytest.approx(-.060)
    assert d.out_y == pytest.approx(-.060)
    assert d.tilt == pytest.approx(-.050)
    assert fork.early_y != d.early_y and fork.out_y != d.out_y
    d.observe(sample(9, speed=.500))
    d.read(effect(3, label=dict(incoming=-1., outgoing=1.)))
    assert d.out_y == pytest.approx(-.060)


def test_missing_mark_cannot_stand_in_for_confirmation():
    d = incoming()
    d.read(effect(1, label=dict(incoming=-2., outgoing=1.)))
    d.read(effect(1, preview=True))
    for i in (6, 7, 8):
        mark = sample(i, speed=-.060)
        if i == 7:
            mark['ball'] = None
        d.observe(mark)
    d.read(effect(2, label=dict(incoming=-1., outgoing=1.)))
    assert d.early_y == pytest.approx(-.060)
    assert d.out_y is d.tilt is None


def test_rejects_unavailable_wrist_stamp():
    mark = sample(0)
    mark['wrist']['stamp'] = mark['gate']['read']+.001
    with pytest.raises(ValueError, match='Unavailable'):
        OpticalDrift().observe(mark)


def test_no_late_reconstruction_of_missing_initial_wrist_or_absent_preview():
    d = OpticalDrift()
    for i in range(-5, 5):
        mark = sample(i)
        if i >= 0:
            mark['wrist'] = None
        d.observe(mark)
    d.read(effect(1, label=dict(incoming=-2., outgoing=1.)))
    for i in range(5, 14):
        d.observe(sample(i))
    d.read(effect(2, label=dict(incoming=-1., outgoing=1.)))
    assert d.vy == pytest.approx(.040)
    assert d.vx is d.early_y is d.out_y is d.tilt is None
