import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import patch_speed as study
from scripts.continual import patch_speed_score as score


def test_optical_stage_uses_only_the_current_ratio():
    frames = [dict(choice=dict(ratio=x)) for x in (.55, .55, .60, .71, .72)]
    assert study.stage(frames).tolist() == [0, 0, 1, 1, 2]
    np.testing.assert_array_equal(study.stage(frames[:2]), study.stage(frames)[:2])


def test_feedback_is_joint_local_and_keeps_absolute_rate_and_bounds():
    x = np.arange(3*35, dtype=float).reshape(3, 35)/100
    a = np.zeros((3, 3, 2))
    a[1, 0] = [1., 2.]
    a[1, 1] = [-.5, 0.]
    a[1, 2] = [0., 3.]
    w = study.controls(.5*a, a)
    y = study.rates(x, np.arange(3), w)
    np.testing.assert_array_equal(y[0], x)
    np.testing.assert_array_equal(y[2, :, 2::11], x[:, 2::11])
    np.testing.assert_array_equal(y[2, :, :2], x[:, :2])
    np.testing.assert_allclose(y[2, 1, 3::11] - x[1, 3::11], 1. + 2.*study.AXIS)
    np.testing.assert_allclose(y[4, 1, 3::11] - x[1, 3::11], -1. - 2.*study.AXIS)
    np.testing.assert_allclose(y[3, 1, 3::11], x[1, 3::11])
    for k in (2, 3, 4):
        np.testing.assert_allclose(y[k, 1, 5::11] - x[1, 5::11], -.5)
        np.testing.assert_allclose(y[k, 1, 8::11] - x[1, 8::11], 3.*study.AXIS)


def test_disk_check_keeps_actual_contact_requirements_and_deadline():
    b = np.zeros((2, 5, 7))
    b[:, 1:, (0, 1, 6)] = .08
    b[:, 1:, 3] = np.arange(1, 5)
    b[0, 2, 0] = .05
    b[1, 2, 6] = .04
    assert study.consecutive(b, 4).tolist() == [1, 3]
    assert study.consecutive(b, 4, disk=True).tolist() == [1, 1]
    b[1, 2, 6] = .08
    b[1, 1, 1] = .0449
    assert study.consecutive(b, 4, disk=True).tolist() == [1, 0]


def test_matched_fit_and_feedback_checks():
    x = json.loads(gzip.decompress((study.ROOT/"results.json.gz").read_bytes()))
    model = json.loads((study.ROOT/"fit.json").read_bytes())
    from hashlib import sha256
    for archive in (x, model):
        for name, digest in archive["pins"].items():
            assert sha256(Path(name).read_bytes()).hexdigest() == digest
    for fit in model["fits"].values():
        assert len(fit["log"]) == 14
        assert all(r["rejected"] <= 40 for r in fit["log"])
    for panel, rows in x["data"].items():
        for name in score.NAMES:
            assert score.aggregate(rows, name) == x["stats"][panel][name]
        for r in rows:
            if r["offer"] == 0:
                for a, b in (("disk", "reset"), ("prior", "prior_reset")):
                    assert r["actors"][a] == r["actors"][b]
            for a in r["actors"].values():
                n, high, disk = np.array(a["phases"])
                assert (disk <= n).all() and (high <= n).all()
                assert a["floor"] == min(n)
                for speed, _, radius, _, _, center, worst in a["contacts"]:
                    assert worst <= center
                    if radius <= study.RADIUS:
                        assert worst <= speed + 1.e-9


def test_disk_metric_is_distinct_from_position_tolerance():
    from scripts.continual import patch_speed_position as position

    x = json.loads(gzip.decompress((study.ROOT/"position.json.gz").read_bytes()))
    for panel, rows in x["rows"].items():
        for i, key in enumerate(position.ROLES):
            assert position.contrast(rows, i) == x["summary"][panel][key]
        for r in rows:
            floors = np.asarray(r["by_offset"])
            np.testing.assert_array_equal(floors[0, 0], r["timing"])
            np.testing.assert_array_equal(floors.min(0), [r["all"], r["high"]])
    assert any(r["proxy"] != r["all"] for r in x["rows"]["adapt"])
