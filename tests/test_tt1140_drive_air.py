"""Isolated component checks and the zero-command TT1141 court evidence."""
from dataclasses import asdict
from pathlib import Path

import numpy as np

from scripts.experimental import tt1140_drive_air as D, tt1141_neutral_drive as N
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_reference_memory():
    # Exercise only the play operator and filter, disconnected from any arm.
    for p in D.PROFILES.values():
        drive = D.Drive(p, 1/480, np.zeros(5), -np.ones(5), np.ones(5))
        high = np.full(5, 12.4 * D.COUNT)
        for _ in range(p.poll_steps - 1):
            assert not drive.advance(high).any()
        first = drive.advance(high).copy()
        expected = 12 * D.COUNT - drive.play
        np.testing.assert_allclose(first, drive.alpha * expected)
        assert np.all(first > 0.) and np.all(first < expected)
        # One count of reverse travel remains inside every clearance band.
        for _ in range(p.poll_steps):
            drive.advance(high - D.COUNT)
        np.testing.assert_allclose(drive.transmitted, expected)
        assert np.all(drive.goal > first)
        # Returning to zero from above leaves the opposite flank engaged.
        for _ in range(p.poll_steps):
            drive.advance(np.zeros(5))
        np.testing.assert_allclose(drive.transmitted, drive.play)
        for target in (10., -10.):
            for _ in range(64):
                assert np.max(abs(drive.advance(np.full(5, target)))) <= 1.


def test_air_power_and_lift_bound():
    rel = np.array([.7, -.2, -1.1])
    speed = np.linalg.norm(rel)
    drag = -D.BALL_MASS * D.DRAG * speed * rel
    for scale in (0., 1., 100., 1e6):
        spin = scale * np.array([1., .75, -.9])
        assert not D.air_force(np.zeros(3), spin).any()
        force = D.air_force(rel, spin)
        lift = force - drag
        np.testing.assert_allclose(force @ rel, drag @ rel, atol=1e-15)
        np.testing.assert_allclose(lift, drag - D.air_force(rel, -spin), atol=1e-15)
        assert np.linalg.norm(lift) <= D.BALL_MASS * D.LIFT * speed**2 / D.BALL_RADIUS
    for p in D.PROFILES.values():
        speeds = [np.linalg.norm(p.wind(t / p.gust_hz)) for t in (0., .25, .75)]
        np.testing.assert_allclose(speeds, p.mean_mps + p.gust_mps * np.array([0., 1., -1.]))


def test_neutral_witness():
    summary = _read(N.ROOT/'summary.json')
    assert all(_hash(Path(f)) == h for f, h in summary['pins'].items())
    assert summary['tape'] == _hash(N.ROOT/'neutral.json.gz')
    rows = _read(N.ROOT/'neutral.json.gz')
    assert rows.keys() == D.PROFILES.keys() == D.SEEDS.keys()
    seeds = [s for group in D.SEEDS.values() for s in group]
    assert len(set(seeds)) == len(seeds) and N.SMOKE not in seeds
    for name, row in rows.items():
        tape, proof = row['tape'], row['proof']
        assert summary['checks'][name] == proof
        assert tape['physics'] == summary['profiles'][name] == asdict(D.PROFILES[name])
        assert summary['reserved'][name] == list(D.SEEDS[name])
        assert tape['seed'] == summary['neutral_seed'] == N.SMOKE
        assert not tape['observed'] and not np.any(tape['actions'])
        assert proof['gap'] > 0. and proof['minimum_m'] > 0.
        assert proof['samples'] == 1 + round(tape['time'] * 480)
        assert proof['trace'] == tape['motor']['goals_and_force_sha256']
        assert len(proof['verified']) == tape['score']
        assert proof['verified'] == [[e['index'], e['time']] for e in tape['events']
                                     if e['kind'] == 'bounce']
    assert rows['geared']['tape']['events'][0] == rows['draft']['tape']['events'][0]
    assert rows['geared']['proof']['trace'] != rows['draft']['proof']['trace']
