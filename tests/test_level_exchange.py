import numpy as np
import pytest

from scripts.continual import level_exchange as study
from scripts.continual import level_exchange_speed as speed


def test_remount_preserves_bearing_and_base_with_flex():
    p = np.zeros(142)
    p[121:124] = np.array([.3, .4, 1.]) / np.sqrt(1.25)
    base = np.array([.001, .002, .003])
    p[124:127] = base + .004*p[121:124]
    p[127] = base[2]
    p[108] = .10
    q = study.remount(p, -.05)
    n = q[121:124]
    assert study.pitch(n) == pytest.approx(-.05)
    assert n[0]/n[2] == pytest.approx(.3)
    assert np.linalg.norm(n) == pytest.approx(1)
    np.testing.assert_allclose(q[124:127] - .004*n, base)
    np.testing.assert_allclose(study.remount(q, study.pitch(p[121:124])), p, atol=1e-12)
    np.testing.assert_array_equal(study.remount(p, study.pitch(p[121:124])), p)


def test_recenter_then_freeze_at_earlier_expiry():
    u = np.zeros((8, 5), int)
    u[:, 1] = [0, 0, 8, 16, 24, 32, 33, 33]
    f = dict(tape=u, start=2, stop=7, params=np.zeros(142))
    v, clipped = study.translate(f, [0, 12, 0, 0, 0], 5)
    assert clipped == [4]
    assert v[:, 1].tolist() == [12, 12, 20, 28, 34, 34, 34, 34]
    assert u[-1, 1] == 33
    with pytest.raises(AssertionError):
        study.translate(f, np.zeros(5), 8)


def test_timing_and_polarity_minima_are_per_attempt():
    a = np.full((3, 13), 2)
    b = np.full_like(a, 2)
    a[0, 0] = 1
    b[0, -1] = 1
    b[1, 2] = 0
    rows = [dict(data={"000": dict(hits=x.tolist())}) for x in (a, b)]
    for stress, expected in [("nominal", [2, 2]), ("timing", [1, 1]), ("joint", [1, 0])]:
        np.testing.assert_array_equal(study.counts(rows, "000", "hits", stress), expected)


def test_factorial_and_first_attempt_controls():
    x = study.grade.read(speed.DATA)
    assert study.grade.pins(map(study.Path, x["pins"])) == x["pins"]
    for actor, rows in x["panels"].items():
        assert study.summary(rows) == x["stats"][actor]
        for r in rows:
            assert set(r["data"]) == set(study.FACTORS)
            for k, item in r["data"].items():
                if not r["offer"]:
                    assert item == r["data"]["000"]
                if k[1] == k[2]:
                    assert not item["clipped"]
                assert (np.asarray(item["hits"]) >= item["high"]).all()
    rows = x["panels"]["adapt"]
    def displaced(k):
        n = study.counts(rows, k, "hits", "nominal")
        return [r["seed"] for i, r in enumerate(rows) if n[i] < r["data"]["000"]["hits"][0][6]]
    assert displaced("100") == displaced("111") == [172611, 172614, 172630]


def test_contact_speed_terms_and_off_face_diagnostic():
    x = study.grade.read(study.ROOT/"speed.json.gz")
    assert study.grade.pins(map(study.Path, x["pins"])) == x["pins"]
    for r in x["rows"]:
        for outcomes in r["data"].values():
            for h in outcomes:
                v = np.array(h)
                np.testing.assert_allclose(v[:, 0], v[:, 5]+v[:, 6], atol=1.e-12)
                assert np.all(v[:-1, 2] <= .076)
    r = next(r for r in x["rows"] if r["seed"] == 172630)
    assert r["data"]["000"][6][3][2] < .076 < r["data"]["100"][6][3][2]
