"""Command, sensor-boundary, scoring and independent reissue checks."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts.experimental import tt1060_bounce_world as W, tt1061_wrist_bounce as V
from scripts.experimental.tt4_transfer_trial import _hash, _read

CONTROL = np.zeros(6)
ROOT = Path('artifacts/tt1062_bounce_optics')
REPLAY = Path('artifacts/tt1063_bounce_replay')
OFFSET = Path('artifacts/tt1064_clear_grasp')


def test_native_limits_delay_and_reset():
    w = W.BounceWorld(physics={'mass': 1.25, 'delay_steps': 8, 'strength': .8})
    try:
        stride, lo, hi = w.limits
        assert w.arena.model.body('ball').mass[0] == pytest.approx(.0027*1.25)
        assert w.arena.control_dt == W.DT
        assert w.arena.model.opt.timestep == pytest.approx(W.DT/8)
        np.testing.assert_allclose(stride[:5], 5.2/60.)
        assert np.all((lo < W.READY) & (W.READY < hi))
        for invalid in ([0.]*5, [0.]*5+[.1], [0.]*4+[np.nan, 0.], [.8001]+[0.]*5):
            with pytest.raises(ValueError):
                w.step(invalid)
        assert w.ticks == 0
        assert not w.step([.1]+[0.]*5)
        assert abs(w.arena.joints[0] - W.READY[0]) < .0001
        assert w.arena.data.ctrl[w._axes][0] == pytest.approx(W.READY[0]+.1*stride[0])
        w.step(CONTROL)
        assert w.arena.joints[0] > W.READY[0]+.001
        w.reset(11)
        assert w.ticks == w.score == 0 and w.reason is None
        np.testing.assert_array_equal(w.arena.joints, W.READY)
    finally:
        w.close()


def test_drop_ends_and_reissue_detects_tampering():
    w = W.BounceWorld()
    try:
        for _ in range(200):
            if w.step(CONTROL):
                break
        assert w.reason == 'drop'
        tape = w.record()
        assert tape['score'] == 4 and tape['ticks'] == 96
        with pytest.raises(RuntimeError):
            w.step(CONTROL)
        assert w.reissue(tape) == tape
        altered = deepcopy(tape)
        altered['events'][1]['incoming'][2] *= .5
        with pytest.raises(ValueError):
            w.reissue(altered)
        assert w.record() == tape
        w.reset(1)
        assert w.record()['events'][0]['ball'] != tape['events'][0]['ball']
    finally:
        w.close()


def test_small_contact_or_falling_past_the_blade_never_scores():
    w = W.BounceWorld()
    try:
        for x in [0., .15]:
            w.reset(10)
            w.arena.ball[:] = W.CENTER + (x, 0., .035)
            w.arena.velocity[:] = (0., 0., -.05)
            for _ in range(150):
                if w.step(CONTROL):
                    break
            assert w.score == 0 and w.reason in ('resting', 'drop', 'rim_or_underside')
            assert (w.arena.contacts > 0) == (x == 0.)
    finally:
        w.close()


def test_black_wrist_has_no_external_fallback_or_simulator_position():
    w = V.WristWorld(view='wrist')
    try:
        blank = {'wrist': np.zeros((V.HEIGHT, V.WIDTH, 3), dtype=np.uint8)}
        assert not w._lenses
        with patch.object(w, 'rgb', return_value=blank) as read:
            for _ in range(4):
                x, q, ref = w.observe()
                assert x is None
                q[0] += 1.
                ref[0] += 1.
                _, q2, ref2 = w.observe()
                assert q[0] != q2[0] and ref[0] != ref2[0]
                w.step(CONTROL)
            assert read.call_count == 4
    finally:
        w.close()


def test_recorded_wrist_hybrid_and_fixed_share_physics():
    summary = _read(ROOT/'summary.json')
    assert all(_hash(Path(k)) == v for k, v in summary['pins'].items())
    reference = None
    for view, stats in summary['views'].items():
        path = ROOT/f'{view}.json.gz'
        assert _hash(path) == stats['file']
        rows = _read(path)
        events = [row['tape']['events'] for row in rows]
        if reference is None:
            reference = events
        assert events == reference
        assert all(row['missing'][0] == 0 for row in rows)
        assert stats['estimates'] + sum(len(row['missing']) for row in rows) == stats['ticks']
        assert stats['position_mm'][0] < 2.
    assert min(summary['rigs']['TT905']['optical_depth_m']) > 0
    assert max(summary['rigs']['TT1051']['optical_depth_m']) < 0
    for r in summary['rigs'].values():
        assert not r['checked_adjacent_pairs']
        assert any(s['inside'] for s in r['shells'])


def test_scorer_has_distinct_airborne_proofs_and_mount_variant_is_clear():
    for folder in [REPLAY, OFFSET]:
        report = _read(folder/'summary.json')
        if folder == OFFSET:
            assert report['protocol'] == _hash(OFFSET/'protocol.json')
            assert report['scores'] == [22, 22] and report['ends'] == [None, None]
            assert report['original']['mass'] == report['changed']['mass']
            assert report['original']['inertia'] != report['changed']['inertia']
            assert not any(r['inside'] for r in report['ready_shells'])
            assert report['blade_gripper_m'] > .0025
        else:
            assert report['trials'] == 11 and report['credited'] == 76
            assert report['blade_gripper_m'] < 0 and report['nearest_m'] > 0
        path = folder/'flights.json.gz'
        assert _hash(path) == report['evidence']
        for row in _read(path):
            assert _hash(Path(row['file'])) == row['digest']
            assert row['rgb'] and row['nearest'][2] > 0
            ids = [k for k, _ in row['verified']]
            assert len(ids) == len(set(ids)) == row['score']
            previous = 0.
            for i, time in row['verified']:
                event = row['impacts'][i-1]
                assert previous < event['start'] < event['launch'] < time == event['apex']
                assert event['air'] >= W.MIN_AIRBORNE and event['gap'] >= W.MIN_GAP
                assert event['rise'] >= W.MIN_RISE and event['incoming'] < -W.MIN_IMPACT_SPEED
                assert event['launch_vz'] > W.MIN_LAUNCH_SPEED
                previous = time
