"""CL1951. Public observation timing, bounded commands, and archived grades."""
import json

import numpy as np

from scripts.continual import high_window_player as player, high_window_control as control
from scripts.continual import high_window_panel as panel, high_window_audit as audit
from scripts.continual import high_window_paths as paths, high_window_fit as fit


def settings():
    return np.array([[.08666666666666667]*5, [-1.92, -1.745, -1.69, -1.66, -2.74],
                     [1.92, 1.745, 1.69, 1.66, 2.84]])


READY = np.array([0., -1.745, -1.69, 1.58, -.72])
PACKET = np.array([.11, 1.28, 1.45, .16, -3., .45])
CUE = np.array([.29, 1.31, .6, .18, -2.33, -.18])


def samples(cue=CUE):
    return np.tile(PACKET, (16, 1)), np.tile(cue, (16, 1))


def approach(first=25, mode='early', cue=CUE, role='fixed'):
    predictor = panel.Predictor(samples(cue), role)
    actor = control.Preparation(READY, settings(), predictor, mode)
    track = [None]*first+[PACKET]*20
    commands = np.array([actor.write(p) for p in track])
    return actor, commands


def test_delayed_lift_and_pan():
    actor, u = approach()
    assert not u[:16].any() and u[16, 1] > 0
    assert not u[:28, 0].any() and u[28, 0] > 0
    assert actor.finish(CUE)
    assert abs(u).max() <= .8
    np.testing.assert_allclose(actor.state, READY+u.sum(axis=0)*settings()[0], atol=1.e-10)


def test_abort_short():
    actor, u = approach(first=14)
    assert not u.any()
    assert not actor.finish(CUE)


def test_unseen_packet_is_irrelevant():
    model = panel.Predictor(samples(), 'fixed')
    actor = control.Preparation(READY, settings(), model)
    for packet in [None]*23+[PACKET]*3:
        actor.write(packet)
    assert actor.sign == 0.
    actor.write(None)
    assert actor.packet is None
    actor.write(PACKET)
    assert not actor.finish(CUE)


def test_height_abstention():
    cue = CUE.copy()
    cue[1] = 1.226
    narrow, _ = approach(cue=cue)
    broad, _ = approach(cue=cue, role='broad')
    assert broad.finish(cue) and not narrow.finish(cue)


def test_side_check():
    alternate = CUE*[-1., 1., 1., -1., 1., 1.]
    left, u = approach(cue=alternate)
    right, v = approach()
    assert not left.finish(CUE) and not right.finish(alternate)
    np.testing.assert_allclose(u[:, 0], -v[:, 0])


def test_carry_and_reset():
    old = samples()
    for name, count in [('fixed', 16), ('carry', 17), ('reset', 16)]:
        model = panel.Predictor(old, name)
        actor = control.Preparation(READY, settings(), model)
        for packet in [None]*24+[PACKET]*4:
            actor.write(packet)
        assert len(model.examples[0]) == 16
        actor.finish(CUE)
        assert len(model.examples[0]) == 16+(name != 'fixed')
        model.begin()
        assert len(model.examples[0]) == count
    assert len(old[0]) == 16


def test_movement_limits_and_clock():
    with np.load(fit.BANK) as archive:
        bank = archive['keys'], archive['codes']
        assert bank[0].shape == (2774, 6)
        for hand in (1., -1.):
            f = CUE*[hand, 1., 1., hand, 1., 1.]
            z = player.code(bank, f)
            assert z[0]*hand > 0. and 26. < z[10] < 44.
            write = player.actions(f, READY, settings(), bank, lag=1.)
            assert write.shape == (46, 5) and abs(write).max() <= .8
            later = player.actions(f, READY, settings(), bank, lag=1., update=(20, f+.005))
            np.testing.assert_array_equal(write[:20], later[:20])


def test_rejoin_prefix():
    tape = np.zeros((46, 5))
    changed = tape.copy()
    changed[4:, 0] = .15
    offset = np.array([.1, .2, .13, -.3, .2])
    a = player.rejoin(tape, offset, CUE, settings())
    b = player.rejoin(changed, offset, CUE, settings())
    np.testing.assert_array_equal(a[:4], b[:4])
    np.testing.assert_allclose((a-tape).sum(axis=0)*settings()[0]+offset, 0., atol=1.e-10)
    assert np.array_equal(player.rejoin(changed, np.zeros(5), CUE, settings()), changed)


def test_archive_public_reconstruction():
    published = json.loads(audit.REPORT.read_bytes())
    rebuilt = audit.calculate([int(k) for k in published['panels']])
    assert published == rebuilt
    assert published['panels']['914']['results']['base']['legal'][0] == 89
    assert published['panels']['914']['audit']['reissued'] == 113*len(panel.ROLES)
    assert published['calibration']['early']['gains'] == 2
    assert published['calibration']['early']['losses'] == 1


def test_locks():
    assert paths.digest(paths.PLAN) == paths.LOCK and paths.digest(panel.PLAN) == panel.LOCK
