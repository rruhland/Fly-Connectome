import json

import numpy as np
import pytest

from scripts.continual import rally_rebuild as motor, rally_rebuild_geometry as geometry
from scripts.continual import rally_rebuild_teacher as prior, rally_rebuild_score as scoring


@pytest.fixture(scope="module")
def sample():
    games = prior.read(prior.PRACTICE)['games']
    limits = np.asarray(prior.read(prior.CUTS)['limits'])
    with np.load(prior.BANK) as data:
        bank = data['keys'], data['codes']
    for g in games:
        obs = g['points'][0]['obs']
        for request in g['requests'][1:]:
            t = request['tick']
            f = request['choice']['f']
            if f[1] > 1.26 and abs(f[0]) > .23:
                k = next(i for i in range(t, 0, -1) if obs[i][0])
                history = [o[1] for o in obs[k:t]]
                yield games, bank, limits, obs[k][3], history, np.asarray(f), obs[t:t+40]
                return


def test_labels_do_not_revise_pending_input(sample):
    games, bank, limits, ref, track, f, _ = sample
    for mode in ('carry', 'reset', 'frozen'):
        forecast = motor.Forecast(games, mode)
        n = len(forecast.x)
        actor = motor.Incoming(ref, limits, forecast, bank)
        actions = np.stack([actor.write(packet) for packet in track])
        assert not actions[:actor.first+3].any()
        assert actions.any()
        assert len(forecast.x) == n
        assert actor.cue(f)
        assert len(forecast.x) == n+(mode != 'frozen')
        forecast.begin()
        assert len(forecast.x) == n+(mode == 'carry')


def test_no_sight_does_not_steer(sample):
    games, bank, limits, ref, track, f, _ = sample
    actor = motor.Incoming(ref, limits, motor.Forecast(games), bank)
    assert not np.asarray([actor.write(None) for _ in track]).any()
    assert not actor.cue(f)
    zeros = np.zeros((46, 5))
    np.testing.assert_array_equal(actor.stroke(f, zeros, False), zeros)


def test_revision_can_only_change_later_writes(sample):
    games, bank, limits, ref, track, f, obs = sample
    actor = motor.Incoming(ref, limits, motor.Forecast(games), bank)
    for packet in track:
        actor.write(packet)
    assert actor.cue(f)
    base = np.zeros((46, 5))
    initial = actor.stroke(f, base, True)
    sight = motor.renewed(row[1] for row in obs)
    assert sight
    revised = actor.stroke(f, base, True, sight)
    np.testing.assert_array_equal(initial[:sight[0]], revised[:sight[0]])
    assert np.max(abs(revised)) <= .8
    assert not np.array_equal(initial, revised)


def test_pessimism_never_exceeds_known_radius():
    from scripts.experimental.tt1065_rotary_transfer import Arm
    arm = Arm()
    rng = np.random.default_rng(15)
    shift = np.load(prior.SHIFT)['shift']
    q = rng.uniform(-1., 1., (120, 5))
    p = arm.pose(q)
    n = p[:, 3:]
    t = np.cross(n, rng.standard_normal(n.shape))
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    radius = rng.uniform(0., .076, len(q))
    xyz = p[:, :3]+shift+.026*n+radius[:, None]*t
    margin = geometry.relaxed(arm, shift, xyz, q[:, 0]-.03, q[:, 0]+.03,
                              q[:, 1]-.02, q[:, 1]+.02)
    assert (margin <= radius+1.e-9).all()


def test_committed_panels_are_paired():
    data = json.loads(scoring.REPORT.read_bytes())
    assert prior.pins(data['pins']) == data['pins']
    for panel, count in [('909', 159), ('914', 113)]:
        rec = data['results'][panel]
        ordinary = rec['scores']['base']['legal'][0]
        for val in rec['scores'].values():
            assert val['n'] == count
            assert val['legal'][0] == ordinary+val['gains']-val['displaced']
            assert val['stable'] <= min(val['legal'])
        assert rec['audit']['reissued'] == count*len(rec['scores'])
    transfer = data['results']['914']['scores']
    assert transfer['base']['legal'][0] == 89
    assert transfer['carry']['legal'][0] == 90
    assert transfer['carry']['stable_saved'] == 0
    assert transfer['carry']['different_from_frozen'] > 0
