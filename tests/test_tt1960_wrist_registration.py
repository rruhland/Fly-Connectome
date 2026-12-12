import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.setrecursionlimit(max(5000, sys.getrecursionlimit()))

from scripts.experimental import tt1960_wrist_registration as pilot


def test_orientation_recovers_the_registration_convention():
    nominal = pilot.audit.survey(pilot._read(pilot.ROOT / 'survey.json'))
    with np.load(pilot.ROOT / 'wrist.npz') as packet:
        encoders = packet['encoders'][::4]
    rotation = Rotation.from_euler('zyx', [-15, 7, 11], degrees=True).as_matrix()
    installed = pilot.P.J.E.Registration(dict(rotation=rotation, rows=[], count=0))
    observations = []
    for q in encoders:
        camera = installed.at(nominal.at(q))
        points = []
        for mark in pilot.TARGET:
            pixel = camera.project(mark.position)
            assert pixel[2] > 0
            points.append((mark.position, SimpleNamespace(center=pixel[:2], radius=0.)))
        observations.append((q, points))
    np.testing.assert_allclose(pilot.fit(nominal, observations)['rotation'], rotation, atol=1e-13)
    with pytest.raises(ValueError, match='Too few distinct'):
        pilot.fit(nominal, [(q, points[:2]) for q, points in observations])


def test_recorded_rgb_recreates_registration_and_public_commands():
    calibrated = pilot.calibrate()
    checkpoint = calibrated['checkpoint']
    saved = pilot._read(pilot.ROOT / 'calibration.json')
    assert checkpoint == saved['checkpoint']
    assert calibrated['held_rms_px'] == saved['held_rms_px']
    assert calibrated['held_rms_px'] < 1.5
    summary = pilot._read(pilot.ROOT / 'summary.json')
    assert len(summary['runs']) == len(pilot.baseline.JOBS)

    protocol = pilot.baseline.check()
    for run in summary['runs']:
        path = pilot.ROOT / f"{run['profile']}-wrist.json.gz"
        assert run['tape_sha256'] == pilot._hash(path)
        tape = pilot._read(path)
        nominal = pilot.audit.survey(tape['survey'])
        player = pilot.baseline.Actor(nominal, np.array(tape['limits']), checkpoint,
                                      protocol['transfer'])
        player.begin('bounce')
        for (obs, q, ref, x), expected in zip(tape['history'], tape['trial']['actions'], strict=True):
            sight = None if obs is None else SimpleNamespace(center=np.array(obs[:2]), radius=obs[2])
            assert player.command(sight, np.array(q), np.array(ref), obs).tolist() == expected
            assert player.history[-1][-1] == x
        assert player.bounce.state() == tape['state']
