import json
import numpy as np
import pytest

from scripts.continual import rally_rebuild_front as player
from scripts.continual import rally_rebuild_front_score as audit
from scripts.continual import rally_rebuild_front_fit as fit
from scripts.continual import rally_rebuild_front_pilot as pilot
from scripts.continual import rally_rebuild_front_trial as trial


def test_two_read_camera_delay():
    ball = [[.1, -.35, 1.3, .01, 3., .4]]*5
    blade = [[120., 240., .12, .06, .33, .40]]*5
    early = player.camera_key(ball, blade)
    assert early is not None
    contaminated = blade[:3]+[[999.]*6]*3
    np.testing.assert_array_equal(early, player.camera_key(ball+[None], contaminated))
    assert player.camera_key(ball, [None]*3+blade[3:]) is None
    with pytest.raises(ValueError):
        player.camera_key(ball[:4], blade)


def test_forecast_only_lifts_shoulder():
    limits = np.asarray(fit.read(pilot.CUTS)['limits'])
    ref = [0., -1.7, -1.55, 1.45, -.72]
    actor = player.Early(ref, limits, None, None, .027, [0., 1.3])
    early = np.stack([actor.write(None) for _ in range(10)])
    assert not early[:, [0, 2, 3, 4]].any()
    assert np.all(early[:, 1] > 0.)
    packet = [0., .55, .9, .12, -1.9, 0.]
    assert actor.write(packet)[1] < 0
    assert not actor.allowed
    idle = player.Early(ref, limits, None, None, .027, [0., .9])
    assert not idle.write(None).any()


def test_timing_contrast_changes_only_shoulder():
    data = fit.read(fit.ROOT/'trial_909.json.gz')
    for r in data['rows']:
        first = np.array(audit.branch(r, 'sight_zero')['tape'])
        late = np.array(audit.branch(r, 'later_zero')['tape'])
        d = first-late
        assert not d[:, [0, 2, 3, 4]].any()
        assert d[:, 1].any()
        assert not d[:r['m']['credit']+8-r['start']].any()


def test_privileged_and_direct_comparisons_are_separate():
    record = json.loads(audit.REPORT.read_bytes())
    assert fit.pins(record['pins']) == record['pins']
    assert record['reissued'] == 159*4
    assert set(record['practice']) == {'base', 'rgb', 'ball', 'fixed'}
    for label in ('909', '914'):
        by_time = record[label]['summary']
        assert by_time['sight_zero']['legal'][0] == 0
        assert by_time['later_zero']['stable'] > 0
    for role in record['practice'].values():
        assert role['legal'][0] == 135+role['gains']-role['displaced']
