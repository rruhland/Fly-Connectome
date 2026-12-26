import json

import numpy as np

from scripts.continual import arrival_posture_delivery as check
from scripts.continual import arrival_posture_level as level


def test_half_read_window_wraps():
    assert check.window(np.array([.3, .7, .9, 6.58, 6.8]), .1, 7).tolist() == [True, False, False, False, True]


def test_encoder_filter_angle_matches_direct_periodic_convolution():
    p = np.array(json.loads(check.PREFIX.read_bytes())['rows'][0]['params'])
    n = 13
    u = np.random.default_rng(1542).normal(size=(3, n))
    taps = np.array(json.loads((check.ROOT/'results.json').read_bytes())['source']['taps']['58'])
    for profile in (taps, None):
        _, a = level.constraints(p, n, [.45, .3, .22], profile)
        samples = (a@u.ravel()).reshape(n, -1)[:, -1]
        if profile is None:
            kernel = np.diff(p[31:58].reshape(3, 9), prepend=0, axis=1)
            full = sum(w[:, None]*np.roll(u, j, axis=1) for j, w in enumerate(kernel.T))
            predicted = .96*np.roll(full, 1, axis=1)+.04*full
        else:
            predicted = sum(w[:, None]*np.roll(u, j, axis=1) for j, w in enumerate(taps.T))
        np.testing.assert_allclose(samples, -check.TICK*predicted.sum(0), atol=1.e-12)


def test_challenge_reproduces_original_maximum_and_meets_set_inclusions():
    records = json.loads((check.ROOT/'results.json').read_bytes())['rows']
    challenge = json.loads((check.ROOT/'level.json').read_bytes())['rows']
    for v, record in zip(records, challenge, strict=True):
        assert v['seed'] == record['seed']
        terms = record['speed']
        np.testing.assert_allclose(terms['nominal'][0], v['nominal'], atol=1.e-7)
        for k in ('nominal', 'desk58', 'shared'):
            assert terms[k][1] <= terms[k][0]+1.e-7
            assert np.all(np.subtract(terms['shared'], terms[k]) <= 1.e-7)


def test_replay_is_periodic_and_cad_force_caps_hold():
    records = json.loads((check.ROOT/'results.json').read_bytes())['rows']
    for trial in records:
        assert trial['arm']['convergence'] < 1.e-6
        assert max(trial['arm']['max_force']) < 3.35


def test_missed_static_masks_are_small_even_at_the_most_favorable_framed_pan():
    import gzip
    lenses = json.loads(gzip.decompress(check.POSES.read_bytes()))['cameras']
    rows = json.loads((check.ROOT/'pan.json').read_text())['rows']
    for g in (1, 3):
        cam = check.lens(lenses[g][0])
        widths = []
        for pose in rows:
            record = pose['checks'][g]
            assert not record['ok']
            if 'empty' in record:
                points = np.column_stack((check.view.CIRCLE*.076, np.full(64, .006)))
                uv = cam.project(np.array(pose['pose']['center'])+points)
                widths.append(np.ptp(uv[:, 0]))
        np.testing.assert_allclose(max(widths), {1: 90.3, 3: 87.3}[g], atol=.1)
