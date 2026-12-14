from dataclasses import replace
import numpy as np
import pytest

from scripts.continual import early_warning as testbed


def test_forecast_matches_batch_fit():
    rng = np.random.default_rng(23)
    records = [(rng.normal(size=3), rng.normal(size=7)) for _ in range(30)]
    target = rng.integers(0, 2, 30)
    model = testbed.Forecast(records[:12])
    matrix = np.array([model.key(x) for x in records])
    diff = matrix[:, None, :] - matrix[None, :, :]
    kernel = .25 + np.exp(-.5*np.sum(diff**2, axis=-1))
    for i, obs in enumerate(records):
        expected = .5 + kernel[i, :i] @ np.linalg.solve(kernel[:i, :i] + np.eye(i), target[:i] - .5)
        assert model.predict(obs) == pytest.approx(np.clip(expected, 0., 1.))
        model.update(obs, target[i])


def test_outcome_cannot_change_its_own_forecast():
    _, rows = testbed.load()
    a = testbed.stream(rows)
    rows[70] = replace(rows[70], outcome=not rows[70].outcome)
    b = testbed.stream(rows)
    assert a[:9] == b[:9] and a[9]['predictions'] == b[9]['predictions']
    assert a[10]['predictions']['combined'] != b[10]['predictions']['combined']
    assert all(x['predictions']['frozen'] == y['predictions']['frozen'] for x, y in zip(a, b))


def test_saved_panels():
    result = testbed.run()
    expected = testbed.read(testbed.ROOT/'results.json')
    assert result['pins'] == expected['pins']
    assert len(result['rows']) == 36
    assert not (result['prediction'] or result['prior'] or result['feedback'])
    for panel, scores in result['panels'].items():
        for k, v in scores.items():
            assert v == pytest.approx(expected['panels'][panel][k])
