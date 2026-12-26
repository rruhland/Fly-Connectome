"""Offline observations only. No scene, learner, launcher or device imports."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('cv2')
from scripts.continual import rotation_optics as optics


def test_pair_labels_and_rotation_convention():
    axes, vectors = optics.setup(52, optics.Panel())
    n = optics.TRIALS
    np.testing.assert_array_equal(axes[:n], axes[n:])
    np.testing.assert_array_equal(vectors[:n] * [-1, 1, 1], vectors[n:])
    np.testing.assert_allclose(optics.spins()[:, 0], [28.749215, 21.370394, -33.379213, -20.338837])
    actual = optics.directions(np.array([[0., 1., 0.]]), np.array([-.1, 0., .05]),
                               np.array([[10 * math.pi, 0., 0.]]))
    np.testing.assert_allclose(actual, [[[0., 1., 0.], [0., 1., 0.], [0., 0., 1.]]], atol=1e-12)


def test_angle_wrap_and_ambiguous_votes():
    for sign in [-1, 1]:
        history = [(0., 2.9 * sign), (32., -2.7 * sign)]
        assert optics.infer(history) == [sign]
        assert optics.decision([sign, -sign]) == 0
    assert optics.infer([(0., 1.), (0., 2.), (100., 3.)]) == []
    assert optics.infer([(0., None), (32., 1.), (64., 1.1)]) == []
    assert optics.decision([]) == 0


def test_schedules_use_read_times_and_no_reused_exposures():
    tracks, _ = optics.records()
    assert [i for i, cross, _, _ in tracks if cross is None] == [51]
    assert [i for i, x, _, _ in tracks if x and x >= 100] == [52, 54]
    for track in tracks[1:]:
        _, cross, height, _ = track
        release = cross - math.sqrt(2 * (height - .026) / 9.81) * 1000
        for panel in optics.PANELS.values():
            for wrist in (False, True):
                prev = -np.inf
                for read, stamp, times in optics.schedule(track, wrist, panel):
                    assert prev < stamp <= read < cross
                    assert times[-1] * 1000 + release < stamp
                    if panel.occluded:
                        assert times[0] >= .020
                    prev = stamp


def test_blank_packets_do_not_encode_rotation():
    optics.cv2.setNumThreads(1)
    track = optics.records()[0][1]
    panel = optics.Panel(0.)
    for wrist in (False, True):
        frames = optics.observe(track, panel, wrist)
        assert frames and all(all(equal) for _, _, equal, _ in frames)
        assert all(len(set(marks)) == 1 for _, _, _, marks in frames)


def test_saved_results_and_pins():
    r = json.loads((optics.ROOT / 'results.json').read_text())
    assert optics.records()[1] == r['sha256']
    for file in (Path(optics.__file__), Path(optics.__file__).with_name('desk_cameras.py'),
                 optics.ROOT / 'PROTOCOL.md'):
        assert r['protocols'][file.name] == hashlib.sha256(file.read_bytes()).hexdigest()
    for panel, data in r['results'].items():
        assert data['summary'] == optics.summarize(data['groups'], panel == 'still')
        for group in data['groups'].values():
            for lead in optics.LEADS:
                views = group[lead]['views']
                assert set(views['both']['equal']) == set(views['side']['equal']) & set(views['wrist']['equal'])
                for view in views.values():
                    assert len(view['positive']) == len(view['negative']) == optics.TRIALS
                    assert len(view['equal']) == view['identical']
                    for i in view['equal']:
                        assert view['positive'][i] == view['negative'][i]
                    if panel in ('blank', 'still'):
                        assert view['identical'] == optics.TRIALS


def test_replay_both_signs_and_blind_pairs():
    optics.cv2.setNumThreads(1)
    source = json.loads((optics.ROOT / 'results.json').read_text())
    replay = optics.grade(optics.records()[0][1], optics.Panel())
    assert replay == source['results']['reference']['groups']['52']
    both = replay['100']['views']['both']
    assert 1 in both['positive'] and -1 in both['negative'] and both['identical'] > 0
