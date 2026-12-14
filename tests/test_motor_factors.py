import numpy as np
import pytest

from scripts.continual import motor_factors as study


def test_paired_effects_cancel_seed_and_pose():
    rate, pose, gain, delay, load, seed = np.indices((2,) * 5 + (8,))
    error = 4*seed + 2*pose + 3*gain - 7*load + 4*rate*delay
    effects, interactions = study.paired(error)
    for name, value in zip(study.FACTORS, (2, 2, 3, 2, -7), strict=True):
        np.testing.assert_array_equal(effects[name], np.full(8, value))
    for name, values in interactions.items():
        np.testing.assert_array_equal(values, np.full(8, 4 if name == "delay_steps" else 0))


def test_design_is_matched():
    with np.load(study.PATH) as data:
        assert data["q"].shape == (32, 8, 63, 5)
        refs = data["ref"]
        assert np.all(np.isfinite(data["q"]))
        for i, (rate, *_) in enumerate(study.CELLS):
            for j, seed in enumerate(study.SEEDS):
                command = study.pattern(seed, rate)
                assert np.all(command[:, -1] == 0)
                np.testing.assert_allclose(command.sum(0), 0., atol=1e-12)
                np.testing.assert_allclose(np.diff(refs[i, j], axis=0),
                                           command[:, :5] * data["stride"], atol=1e-10)
                np.testing.assert_allclose(refs[i, j, 0], refs[i, j, -1], atol=1e-10)


def test_saved_effects():
    result = study.analyze()
    saved = study.screen.read(study.ROOT / "results.json")
    assert result["digest"] == saved["digest"]
    assert result["dominant"] == saved["dominant"]
    for kind in ("effects", "rate_interactions"):
        for key, values in saved[kind].items():
            assert result[kind][key]["mean"] == pytest.approx(values["mean"])
