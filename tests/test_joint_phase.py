"""CL1636 checks for observation order, centered readout and archived results."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import joint_phase as phase


ROOT = Path("artifacts/cl1636_joint_phase")


def read(name):
    return json.loads(gzip.decompress((ROOT / name).read_bytes()))


def test_history_is_local_and_follows_command():
    du = np.array([[1, 2, -1], [3, 0, 0], [2, 0, 1]])
    q = np.array([[0, 5, 0], [1, 5, 0], [3, 6, 1], [4, 7, 1]])
    x, y = phase.increments(du, q)
    np.testing.assert_array_equal(x[:, :, 0], du)
    np.testing.assert_array_equal(x[0, :, 1:], 0.)
    np.testing.assert_array_equal(x[2, 0, :4], [2, 3, 1, 0])
    np.testing.assert_array_equal(y, np.diff(q, axis=0))
    memory = phase.Response()
    assert memory.evidence() is None
    memory.learn(du, q)
    memory.learn(-du, -q)
    assert memory.intervals == 6
    for axis in range(3):
        design = x[:, axis]
        estimate = np.linalg.solve(16 * np.eye(10) + 2 * design.T @ design,
                                   16 * phase.NEUTRAL + 2 * design.T @ y[:, axis])
        np.testing.assert_allclose(memory.coefficients()[axis], estimate)
    for invalid in (q[:-1], q + .5, q * np.nan):
        with pytest.raises(ValueError):
            memory.learn(du, invalid)


def panel():
    x = np.array([[4., 1.], [5., 2.], [6., 1.], [7., 3.]])
    z = np.zeros((4, 2, 9))
    z[:, :, 0] = [1., -1.]
    y = np.zeros((4, 2, len(phase.OFFSETS)))
    y[:, :, 1] = [1., -1.]
    return x, z, y


def test_body_readout_only_sees_paired_differences():
    x, z, y = panel()
    a = phase.fit(x, z, y)
    assert phase.values(a, x[0], z[0, 0]).argmax() == 1
    assert phase.values(a, x[0], z[0, 1]).argmax() == 0
    assert phase.values(a, x[0], None).argmax() == 0
    nuisance = np.random.default_rng(14).normal(size=(4, 1, len(phase.OFFSETS)))
    b = phase.fit(x, z, y + nuisance)
    assert not np.allclose(a['average'], b['average'])
    np.testing.assert_allclose(a['differential'], b['differential'], atol=1.e-12)
    c = phase.fit(x, z, y + np.arange(8).reshape(4, 2, 1))
    for key in a:
        np.testing.assert_allclose(c[key], a[key])


def test_feedback_signs_sum_before_action_selection():
    x, z, y = panel()
    models = [phase.fit(x, z, y, sign) for sign in ('all', 'positive', 'negative')]
    a, b, c = (phase.values(m, x[0], z[0, 0]) for m in models)
    np.testing.assert_allclose(a, b + c, atol=1.e-12)
    np.testing.assert_allclose(c[1], 0., atol=1.e-12)
    assert b[1] > 0.
    assert phase.values(models[2], x[0], z[0, 1])[1] < 0.
    with pytest.raises(ValueError):
        phase.fit(x, z, y, 'both')


def test_only_selected_joint_has_a_different_argument():
    from scripts.continual import monotone_drive as original
    frame = dict(opening=dict(rise=1.2, ratio=.6), choice=dict(originalH=3.1, ratio=.72))
    origin = np.array([1., 2., 3.])
    weights = np.arange(8 * 18) / 100.
    row = np.arange(35.)
    chosen = phase.OFFSETS.index((0, -1, 0))
    out = phase.inputs(frame, origin, row, weights, chosen)
    np.testing.assert_array_equal(out[:13], row[:13])
    np.testing.assert_array_equal(out[15:], row[15:])
    for b, v in [(.45, out[13]), (.77, out[13] + out[14])]:
        expected = original.input_vector(2.1, 2., np.full(3, b), .72, origin, True)
        np.testing.assert_allclose(expected[1] @ weights, v, atol=1.e-12)
    np.testing.assert_array_equal(phase.inputs(frame, origin, row, weights, 0), row)


def test_reconstruct_practice_and_verify_pins():
    fit = read('fit.json.gz')
    assert len(fit['rows']) == 56
    assert fit['choices'] == [list(x) for x in phase.OFFSETS]
    rows = fit['rows']
    for sign, model in fit['models'].items():
        expected = phase.fit(*([r[k] for r in rows] for k in ('visual', 'evidence', 'values')), sign)
        for k in model:
            np.testing.assert_allclose(expected[k], model[k], atol=1.e-10)
    for path, digest in read('results.json.gz')['pins'].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest


def test_screen_scores_from_contacts_and_switch_prefix():
    data = read('results.json.gz')
    panel = [s for s in data['rows'] if not s['surprise'] and len(s['name']) == 3]
    assert len(panel) == 64
    assert len({e['seed'] for s in panel for e in s['events']}) == 24
    for m, stats in data['stats']['primary']['table'].items():
        scores = []
        for s in panel:
            for e in s['events']:
                record = e['table'][m]
                hits = 0
                for v, z, _, t in record['contacts'][1:]:
                    if v <= .05 or z < .045 or t >= e['deadline']:
                        break
                    hits += 1
                assert hits == record['hits']
                if e['offer'] == 0:
                    assert hits == e['probe'][record['choice']]
                scores.append(hits)
        assert stats['hits'] == sum(scores)
        assert stats['reached'] == [sum(n >= j for n in scores) for j in (1, 2, 3, 4, 8)]
    for s in panel:
        switched = next(r for r in data['rows'] if r['surprise'] and all(
            s[k] == r[k] for k in ('name', 'panel', 'group')))
        assert s['events'][:3] == switched['events'][:3]
        assert s['before']['new']['carry'] == s['after']['new']['frozen']


def test_audit_bounds_and_shared_releases():
    check = read('audit.json.gz')
    for path, digest in check['pins'].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest
    data = check['rows']
    assert len(data) == 48 and all(len(batch) == 8 for batch in data)
    assert all(len({(r['seed'], r['panel']) for r in batch}) == 1 for batch in data)
    actions = np.array([[r['probe'] for r in batch] for batch in data])
    groups = np.array([batch[0]['group'] for batch in data])
    h = check['stats']['bounds']
    assert h['unmodified']['hits'] == actions[:, :, 0].sum()
    assert h['best_arm']['hits'] == actions.sum(axis=0).max(axis=1).sum()
    assert h['best_arrival']['hits'] == actions.sum(axis=1).max(axis=1).sum()
    assert h['best_all']['hits'] == actions.max(axis=2).sum()
    assert check['stats']['rotated'][0]['hits'] == sum(
        row['probe'][row['choice']] for batch in data for row in batch)
    cv = check['stats']['omitted']
    for k in range(4):
        fitted = actions[groups != k].sum(axis=0)
        np.testing.assert_array_equal(cv['choices'][k], fitted.argmax(axis=1))
        assert cv['common'][k] == fitted.sum(axis=0).argmax()


def test_cached_offsets_are_causal_single_frame_reads():
    from scripts.continual.joint_phase_practice import phase_inputs
    weights = np.random.default_rng(1636).normal(size=144)
    frames = [dict(opening=dict(rise=1.1, ratio=.55), choice=dict(originalH=h, ratio=.55))
              for h in (7.8, 6.8, 5.8, 4.8)]
    origin = np.array([1., -2., 0.])
    original = np.arange(4 * 35).reshape(4, 35).astype(float)
    x = phase_inputs(dict(frames=frames, origin=origin, x=original), weights)
    np.testing.assert_array_equal(original, x[0])
    for i, frame in enumerate(frames):
        for k in range(len(phase.OFFSETS)):
            row = phase.inputs(frame, origin, original[i], weights, k)
            np.testing.assert_array_equal(x[k, i], row)
    changed = [*frames[:2], dict(opening=dict(rise=.7, ratio=.6),
                                 choice=dict(originalH=115., ratio=.3))]
    z = phase_inputs(dict(frames=changed, origin=origin, x=original[:3]), weights)
    np.testing.assert_array_equal(x[:, :2], z[:, :2])
    assert not np.array_equal(x[:, 2], z[:, 2])
