"""Contracts for the CL1935 phase test and its observational follow-up."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import stroke_phase as policy, stroke_phase_score as score
from scripts.continual import stroke_phase_diagnosis as diagnosis
from scripts.continual.stroke_phase_native import ROOT, PLAN, LOCK, digest, read


@pytest.mark.parametrize('amount', policy.STEPS)
def test_approach_timing(amount):
    tape = np.zeros((46, 5))
    tape[:32, 0] = .1
    tape[18:30, 1] = .8
    tape[8:24, 2] = -.8
    old = tape.copy()
    shifted = policy.shift_tape(tape, 10, 28., amount)
    np.testing.assert_array_equal(tape, old)
    np.testing.assert_array_equal(shifted[:10], old[:10])
    assert abs(shifted).max() <= .8
    np.testing.assert_allclose(shifted[:23, 0].sum(), (23-amount)*.1)
    np.testing.assert_allclose(shifted[22:29, 0], .1)
    np.testing.assert_allclose(shifted[:, 0].sum(), 3.2)
    if amount == 0:
        assert shifted is tape


def test_no_future_camera():
    history = [[0., -.1-.04*i, 1.-.04*i, 0., -3., -1.] for i in range(6)]
    history.extend([[0., -.34, .8, 0., -3., 1.], [0., -.38, .82, 0., -3., .9]])
    assert policy.renewed(history) is None
    velocity = np.asarray(history[-1][3:])
    propagated = velocity*(1.-.13*np.linalg.norm(velocity)/60.)-[0., 0., 9.81/60.]
    history.append([0., -.42, .84, *propagated])
    assert policy.renewed(history) is None
    history.append([0., -.46, .86, 0., -3., .6])

    def stream():
        yield from history
        raise AssertionError('examined a later packet')
    k, f = policy.renewed(stream())
    assert k == 9 and f[2] > k/60.


def test_no_sample_abstains():
    model = policy.Model(read(ROOT/'panel_909.json.gz')['rows'])
    assert model.decide(None) == (dict.fromkeys(policy.ROLES, 0), None)


@pytest.mark.parametrize('path', [score.REPORT, diagnosis.OUT])
def test_pins(path):
    assert digest(PLAN) == LOCK
    pins = json.loads(path.read_bytes())['pins']
    assert all(not Path(f).is_absolute() and digest(f) == h for f, h in pins.items())


def test_matched_replay():
    reports = json.loads(score.REPORT.read_bytes())['panels']
    assert set(reports) == {'909', '914'}
    seen = set()
    for panel in reports:
        rows = read(ROOT/f'panel_{panel}.json.gz')['rows']
        ids = {r['uid'] for r in rows}
        assert len(ids) == 24 and ids.isdisjoint(seen)
        seen |= ids
        assert reports[panel] == score.score(rows)
        for row in rows:
            if row['obs']:
                k = row['obs']['k']
                assert k < row['measured']
                assert all(v[:k+1] == row['q'][0][:k+1] for v in row['q'])
            if panel == '914':
                c = row['choices']
                assert policy.STEPS[c['learned']] == -policy.STEPS[c['opposite']]
    a, b = (reports[panel]['opportunity'] for panel in ('909', '914'))
    assert a['added_hit'] == b['added_hit'] == 0
    assert (a['available'], b['available'], b['stable']) == (0, 3, 1)
    assert reports['914']['roles']['learned'] == [89, 0, 0]
    assert reports['914']['roles']['raw'] == reports['914']['roles']['centered'] == [89, 1, 1]
    assert not (ROOT/'panel_1102.json.gz').exists()


def test_geometry_credit():
    d = json.loads(diagnosis.OUT.read_bytes())
    for panel, key in [(909, 'practice'), (914, 'challenge')]:
        rows = read(ROOT/f'panel_{panel}.json.gz')['rows']
        assert d[key] == diagnosis.forecast(rows)
        assert d[key]['no_touch']['cosine_min'] > .9
    s = d['spatial']
    assert (s['n'], s['changed'], s['added_hits'], s['legal']) == (13, 11, 1, 0)
    assert s['displacement_mm'] > 40 and abs(s['projected_mm']) < 1
