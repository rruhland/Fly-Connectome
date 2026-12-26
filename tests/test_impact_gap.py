"""CL1500. Offline geometry and retrospective evidence checks."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import impact_gap as study


def test_net_envelope_matches_angle_grid():
    launch = [0., -1.712, 1.03]
    v = [0., 2.8, 2.5]
    theta = np.linspace(.025, 1.54, 10000)
    t = -launch[1]/(np.hypot(*v[1:])*np.cos(theta))
    z = launch[2]+np.hypot(*v[1:])*np.sin(theta)*t-.5*study.G*t*t-study.NET
    result = study.clearance(launch, v)
    assert abs(z.max()-result["optimized"]) < 1e-6
    assert result["optimized"] >= result["gravity"]
    with pytest.raises(ValueError):
        study.clearance(launch, [0., -1., 2.])


def test_tangential_shift_is_insensitive_to_normal_impulse():
    n = np.array([0., .8, .6])
    v = np.array([.1, -3., .5])
    w = np.array([.3, 2., 2.])
    tangent = study.tangent(v, w, n)
    assert abs(tangent@n) < 1e-12
    np.testing.assert_allclose(study.tangent(v, w+2*n, n), tangent)
    np.testing.assert_allclose(study.tangent(v, .9*v+2*n, n), 0., atol=1e-12)


def test_normal_uses_only_completed_encoder_reads():
    pose = np.zeros((6, 6))
    pose[:, 4] = -1.
    pose[2, 5] = -.1
    normal = study.normal(pose, 2.5)
    pose[3:] = 99.
    np.testing.assert_array_equal(study.normal(pose, 2.5), normal)
    np.testing.assert_allclose(normal, np.array([0., 1., .15])/np.hypot(1, .15))


def test_recompute_groups_and_crosscheck_timing():
    report = json.loads((study.ROOT/"results.json").read_bytes())
    for name, sha in report["pins"].items():
        assert sha256(Path(name).read_bytes()).hexdigest() == sha
    for role, rows in report["rows"].items():
        assert len(rows) == len({r["launch"] for r in rows}) == 12
        for name, medium in (("stock", False), ("medium", True)):
            subset = [r for r in rows if r["medium"] == medium]
            assert len(subset) == 6
            assert study.stats(subset) == report["summary"][role][name]
        for r in rows:
            p, g = r["public"], r["grader"]
            assert len(p["center"]) == 7 and p["peak"] == np.argmax(p["center"])-3
            assert p["peak_start"] < p["peak_end"] and abs(g["time_error"]) < .25
            assert abs(np.dot(p["normal"], p["tangent"]["0"])) < 1e-10
            assert abs(np.dot(p["normal"], g["residual"])) < 1e-10
            assert g["gravity"] <= g["optimized"]+1e-12
    weak = report["summary"]["alternative"]["medium"]
    assert [weak[k] for k in ("wins", "below", "quarter", "stable", "short")] == [1, 6, 6, 0, 4]
