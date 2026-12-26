import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import paired_lift as study
from scripts.continual.paired_lift_score import flat, frontier, summary


def test_edits_stop_on_time_at_saturation():
    base = np.zeros((21, 5), int)
    base[4:, 1:4] = np.array([4, 12, 20, 28, 34, 34, 30, 22, 14, 6, 0, -2, -2, -2, -2, -2, -2])[:, None]
    edited = study.edit(base, np.zeros(5), 6, 17, 10)
    assert (edited[0] == base).all() and np.any(edited != base)
    assert (edited[:, :6] == base[:6]).all() and (edited[:, 16:] == base[16:]).all()
    assert np.abs(edited).max() <= 34 and np.abs(edited-base).max() <= 12
    assert np.abs(np.diff(edited-base, axis=1)).max() <= 4
    assert np.abs(np.diff(edited, axis=1)).max() <= 8
    acc = abs(np.diff(edited[:, 8:17], axis=1, n=2))
    assert np.all(acc <= np.maximum(4, acc[0]))


def test_unavailable_cue_preserves_every_command():
    a = np.arange(60).reshape(12, 5)
    for cue, k in [(None, 6), (4, None), (9, 6)]:
        assert np.all(study.edit(a, np.zeros(5), cue, 10, k) == a)


def test_joint_requirements_for_power_and_center():
    h = np.zeros((6, 6, 5, 5))
    h[:, :, 1:3] = [.12, .045, .06, .7, 0.]
    h[:, 0, 2, 1] = .044
    h[2, 2, 2, 2] = .061
    h[5, 3, 1, 0] = .05
    h[0, 4, 2, 3] = .9
    h[1, 5, 1, 2] = .067
    n, power, center = study.grade(h, .9)
    assert n[5, 3] == 0
    assert power.tolist() == [False, True, True, False, False, True]
    assert center.tolist() == [False, True, False, False, False, False]


def test_diagnosis_does_not_mix_forks():
    h = np.zeros((2, 2, 4, 5))
    h[:, :, 1:3] = [.18, .05, .045, .6, .01]
    h[0, 0, 2, 1] = .052
    h[1, 0, 2, 1] = .031
    h[0, 1, 2, 0] = .21
    out = frontier(h, .9)
    assert out['nominal'] == 52 and out['robust'] == 50 and out['fast'] == 50
    assert flat(.068, 0., 0.) == pytest.approx(.068*.62**2)
    assert flat(.068, .02, .21) < flat(.068, 0., .21)


def test_archived_screen_and_hashes():
    data = []
    for name in ['prefix', 'results', 'summary']:
        d = json.loads((study.ROOT/(name+'.json')).read_bytes())
        assert study.pins([Path(k) for k in d['pins']]) == d['pins']
        data.append(d)
    for panel, rows in data[1]['panels'].items():
        for k in rows[0]['options']:
            assert summary(rows, k) == data[2]['report'][panel]['stats'][k]
        for r in rows:
            for key in ('early', 'late'):
                a, b = r['options']['archive'], r['options'][key]
                assert np.all(np.array(b['runs']) >= a['runs'])
                if a['pitch'] != b['pitch']:
                    assert b['centered']
