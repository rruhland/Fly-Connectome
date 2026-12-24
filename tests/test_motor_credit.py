import json

import numpy as np

from scripts.continual import motor_credit as study


def test_response_is_prequential_and_does_not_modify_the_seed():
    rng = np.random.default_rng(863)
    x = rng.normal(size=(18, 3, 3))
    y = rng.normal(size=(18, 3))
    seed = study.Fit.empty(3)
    pred, model = seed.predict(x, y)
    for t in range(len(y)):
        for axis in range(3):
            design = np.vstack((np.eye(3), x[:t, axis]))
            rhs = np.r_[np.zeros(3), y[:t, axis]]
            w = np.linalg.lstsq(design, rhs, rcond=None)[0]
            np.testing.assert_allclose(pred[t, axis], w @ x[t, axis], atol=1e-12)
    np.testing.assert_array_equal(seed.read(), 0)
    _, first = seed.predict(x[:7], y[:7])
    _, more = seed.predict(x[7:], y[7:])
    np.testing.assert_allclose(first.transfer(more).read(), model.read())
    np.testing.assert_allclose(first.transfer(more, True).read(), first.read())
    np.testing.assert_array_equal(first.transfer(more).gram, first.transfer(more, True).gram)
    frozen, final = first.predict(x, y, frozen=True)
    assert final is first
    np.testing.assert_allclose(frozen, (x * first.read()).sum(axis=-1))


def test_only_previous_surprise_matters_and_other_axes_exclude_self():
    base = np.array([[1., -2., 0.], [3., 4., 2.], [1., 1., 1.]])
    actual = base.copy()
    x, y = study.evidence(base, actual)
    np.testing.assert_array_equal(x, 0)
    np.testing.assert_array_equal(y, 0)
    actual[0, 1] -= .5
    actual[-1] += 100
    x, _ = study.evidence(base, actual)
    np.testing.assert_array_equal(x[[0, 2]], 0)
    np.testing.assert_allclose(x[1, :, 0], [0, -.5, 0])
    np.testing.assert_allclose(x[1, :, 1], [0, 4 / (4 + .125**2), 0])
    np.testing.assert_allclose(x[1, :, 2], [3 / (4 + .125**2), 0, 2 / (5 + .125**2)])


def test_desk_uses_observed_encoders_and_previous_reference_only():
    def read(q, goal):
        return dict(encoder=[q]*3, issued=[0, goal, goal, goal, 0])
    row = dict(prefix=dict(prep=[read(0., .3), read(.1, .5)]), trace=[read(.4, 0.)])
    m = study.desk_offer(row)
    np.testing.assert_allclose(m.design[:, 0, 0] * m.scale, [.3, .2])
    np.testing.assert_allclose(m.design[:, 0, 5] * m.scale, [0., .2])
    np.testing.assert_allclose(m.response[:, 0] * m.scale, [.1, .2])
    row["trace"][0]["encoder"] = [100]*3
    changed = study.desk_offer(row)
    fit = study.Fit.empty(8)
    for a, b in zip(study.predict_local(fit, m)[1:4:2],
                    study.predict_local(fit, changed)[1:4:2], strict=True):
        np.testing.assert_array_equal(a, b)


def test_directional_flags_look_at_the_issued_target_relative_to_the_encoder():
    design = np.zeros((1, 3, 8))
    design[0, :, 0] = [-1, 1, -1]
    design[0, :, 5] = [2, -2, 0]
    previous = np.array([[1, 1, .05]])
    flags = study.warnings(previous, design)
    np.testing.assert_array_equal(flags["issued_gap"], [[False, True, False]])
    np.testing.assert_array_equal(flags["step"], [[True, False, False]])


def test_reproduces_all_public_histories_and_stop():
    data = study.study()
    saved = json.loads((study.ROOT / "results.json").read_text())
    assert not data["advance"] and data["checks"] == saved["checks"]
    assert data["intervals"] == dict(table=8383, desk=1872)
    assert len(data["summaries"]) == 8
    for name, result in data["summaries"].items():
        expected = saved["summaries"][name]
        for key in ("position", "reference", "actual", "exploratory"):
            assert result[key] == expected[key]
        for model, scores in result["models"].items():
            for key, value in scores.items():
                np.testing.assert_allclose(value, expected["models"][model][key], atol=1e-12)
    base = data["summaries"][study.BASE]
    assert base["position"] == [0, 8, 3, 10, 0]
    assert base["actual"] == [7, 1, 7]
    assert base["models"]["shared"]["miss"] == [6, 1, 6]
    assert base["exploratory"]["issued_gap"] == [12, 9]
