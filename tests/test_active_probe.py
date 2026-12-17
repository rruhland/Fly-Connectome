"""Independent checks on CL389 probe design, causal readout and held-out grading."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

from scripts.continual import active_probe as probe


def test_probe_design_and_return():
    u = probe.commands()
    assert u.shape == (45, 5)
    assert abs(u).max() < .8
    cumulative = u.cumsum(axis=0)
    x = cumulative[3:32:4]
    np.testing.assert_allclose(cumulative[32:], 0., atol=1e-15)
    assert np.all(x[:, 1:3] > 0.)
    centered = x - x.mean(axis=0)
    np.testing.assert_allclose(centered.T @ centered, .32 * np.eye(5), atol=1e-15)


def test_probe_recovers_linear_change_and_ignores_future():
    stride = np.full(5, 100 * probe.COUNT)
    x = np.vstack([np.zeros(5), probe.commands().cumsum(axis=0)])
    ordinary = np.eye(5)
    ordinary[2, 1] = .5
    hidden = np.eye(5)
    hidden[1, 3] = -.4
    hidden[4, 0] = .35
    baseline = np.rint(100 * x @ ordinary.T + 300)
    changed = np.rint(100 * x @ hidden.T @ ordinary.T - 9)
    calibration = probe.response(baseline, stride)
    changed[33:] = np.nan
    np.testing.assert_allclose(probe.estimate(changed, stride, calibration), hidden, atol=1e-14)
    assert abs(probe.issue([2., -2., 1., -1., 0.], hidden)).max() == .8


def test_cl389_rederive_from_encoder_records():
    result = json.loads(Path('artifacts/cl389_active_probe/results.json').read_text())
    for filename, digest in result['pins'].items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == digest
    with gzip.open('artifacts/cl324_joint_coupling/case-0.json.gz') as f:
        records = json.load(f)['rows']
    assert result['launches'] == [r['launch'] for r in records]
    u = np.stack([r['issued'][1] for r in records])
    assert u.shape == (40, 46, 5)
    rows = result['rows']
    idle = np.array(rows['idle']['counts'])
    assert result['passed']
    for row in rows.values():
        assert not row['violations'] and not row['clipped']
        assert len(row['closest']) == 46
        assert min(pair[-1] for pair in row['closest']) > -.003
        error = np.abs(row['counts'] - idle)
        assert error[-1].max() <= 2
        np.testing.assert_array_equal(error[-1], row['end_counts'])
        assert row['settled_by'] == max([0, *(np.where(error > 2)[0] + 1)])

    # Reconstruct each readout by a different solve with a fitted intercept.
    x = probe.commands().cumsum(axis=0)[3:32:4]
    design = np.column_stack([x, np.ones(8)])

    def response(row):
        obs = np.array(row['counts'])[4:33:4] * (2 * np.pi / 4096) / result['stride']
        return np.linalg.lstsq(design, obs, rcond=None)[0][:5].T

    for name, sign in [('ordinary', 0), ('positive', 1), ('negative', -1)]:
        row = rows[name]
        actual = np.eye(5)
        for i, j, angle in [(0, 4, .32 * sign), (1, 3, -.32 * sign)]:
            c, s = np.cos(angle), np.sin(angle)
            actual[np.ix_([i, j], [i, j])] = [[c, -s], [s, c]]
        raw = response(row)
        m = np.linalg.inv(response(rows['prior'])) @ raw
        np.testing.assert_allclose(m, row['estimate'], atol=1e-12)
        for key, matrix in [('unchanged', np.eye(5)), ('calibrated', m),
                            ('raw', raw), ('exact', actual)]:
            sent = np.linalg.solve(matrix, u.reshape(-1, 5).T).clip(-.8, .8)
            error = (actual @ sent).T.reshape(u.shape).clip(-.8, .8) - u
            scores = row['scores'][key]
            np.testing.assert_allclose(np.mean(error**2)**.5, scores['rms'], atol=1e-12)
            per_tape = np.mean(error**2, axis=(1, 2))**.5
            np.testing.assert_allclose(per_tape, scores['by_tape'], atol=1e-12)
            delta = per_tape - row['scores']['unchanged']['by_tape']
            assert sum(delta > 1e-10) == scores['hurt']
            assert sum(delta < -1e-10) == scores['helped']
        rms = row['scores']['calibrated']['rms']
        assert rms < (row['scores']['unchanged']['rms'] if sign else 1e-10)
