from pathlib import Path

import numpy as np
import pytest

from scripts.continual import opening_effect as actor
from scripts.continual import opening_effect_diagnosis as diagnosis
from scripts.continual import opening_effect_score as score
from scripts.continual import repeat_cause as source


def test_activation_consumes_falling_prefix_only():
    a = {"choice": None, "obs": {"samples": [None, {"t": .1, "vz": -.2, "y": .008}]}}
    b = {"choice": {"originalH": 8.}, "rateReadout": {"speed": 2.}, "encoder": [0.] * 3,
         "obs": {"samples": [{"t": .2, "vz": -.7, "y": .003}]}}
    np.testing.assert_allclose(actor.activation([a, b], .7), [1., -1., .25, 0., 1., 0., 0.])
    with pytest.raises(ValueError):
        actor.activation([a, b, b], .7)
    x = np.zeros((8, 35))
    old, new = actor.rates(x, [0, 299])
    assert not old.any() and not new[:2].any() and not new[6:].any()
    np.testing.assert_array_equal(new[2:6, 24], -22.)


def test_missing_motion_is_masked_and_quadratic_score_agrees():
    x = np.array([[1., -1.], [1., 0.], [1., 1.]])
    y = {"vy": np.array([[.2, .1], [np.nan, np.nan], [-.1, -.15]]),
         "y": np.array([[.08, .04], [.03, .02], [-.05, -.07]])}
    model = actor.learn(x, y, np.zeros((3, 2)))
    policy = np.array(model["policy"])
    target = x[0]
    direct = target @ policy[0] @ target
    expected = np.zeros(2)
    for key, scale in actor.SCALES.items():
        w = model["fitted"][key]
        baseline = np.array(w["base"]) @ target
        effect = np.array(w["delta"]) @ target
        expected -= .5 * ((baseline + effect)**2 - baseline**2) / scale**2
    np.testing.assert_allclose(direct, expected)
    assert direct[0] == 0 and np.isfinite(policy).all()


def test_pinned_practice_and_transfer():
    files = [source.read(actor.ROOT / f"{k}.json.gz") for k in ("fit", "results", "diagnosis", "extra")]
    for record in files:
        assert source.pins(map(Path, record["pins"])) == record["pins"]
    trained, screen, extra_diagnostic, extra = files
    assert len(trained["features"]) == 96
    assert tuple(screen["roles"]) == actor.ROLES
    assert tuple(extra_diagnostic["roles"]) == diagnosis.ROLES
    for panel, n in (("original", 57), ("switch", 112)):
        assert score.report(screen["data"][panel]) == screen["stats"][panel]
        assert screen["stats"][panel]["full"]["hits"]["total"] == n
        for r, d in zip(screen["data"][panel], extra_diagnostic["rows"][panel], strict=True):
            assert r["seed"] == d["seed"]
            assert r["indices"][1] == d["indices"][1]
            assert (r["diagnostic"] is None) == (not r["active"])
            if r["diagnostic"]:
                assert r["diagnostic"]["hits"] == d["hits"][1]
    assert extra["stats"]["full"]["hits"]["reached"] == [24, 11, 2, 0, 0]
