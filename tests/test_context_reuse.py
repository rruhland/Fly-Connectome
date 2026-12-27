"""CL1820. Preserve the public evidence boundary, chronology and checksums."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import context_reuse as motor, context_reuse_results as report

ROOT = report.ROOT


def optical(blade):
    # Milliseconds and millimeters with one pixel per mm, face center at y=320.
    out = []
    for t in (-400, -368, -336, -304, -272, *range(-128, 129, 32)):
        z = 200 if t < -200 else 20+t*(-2. if t < 0 else 1.2)-.004905*t*t
        out.append(dict(gate=dict(stamp=t*.001, verified=t >= -64),
                        ball=[300, 320-z, 20], face=[300, 320-blade*t, 77]))
    return out


@pytest.mark.parametrize("blade", [0., -.04, .055])
def test_ratio_in_the_moving_frame(blade):
    evidence = motor.observe(optical(blade))
    assert evidence["ratio"] == pytest.approx((1.2-blade)/(2.+blade))
    assert evidence["blade"] == pytest.approx(blade, abs=1e-9)
    assert evidence["stamp"] == pytest.approx(0.)


def test_absent_or_ambiguous_target_is_missing():
    assert motor.observe([]) is None
    frames = optical(0.)
    assert motor.observe(frames[4:]) is None
    assert motor.observe(frames[:-4]) is None
    assert motor.observe([*frames, frames[-1]]) is None
    for d in frames:
        d["gate"]["verified"] = False
    assert motor.observe(frames) is None


def test_missing_lesson_preserves_previous_estimate():
    h = motor.Memory([])
    a, u = np.full(3, .42), np.array([1, 2, 3])
    b = a+.25
    assert h.choose(a, u, "carry") == (False, None)
    h.add(a, u, dict(ratio=.61))
    h.add(b, u, dict(ratio=.79))
    h.add(a, u, None)
    assert h.choose(a, u+2, "carry") == (True, 0)
    assert h.choose(a, u, "recent") == (False, 1)
    assert h.choose(b, u, "reverse") == (True, 1)
    assert h.choose(a, u+9, "carry") == (False, None)
    assert h.choose(b, u, "reset") == (False, None)
    with pytest.raises(ValueError):
        h.choose(a, u, "hidden")
    with pytest.raises(ValueError):
        motor.key([1., np.nan, 1.], u)


def test_own_evidence_only_after_the_drop():
    raw = [dict(origin=[0]*3, body=[.40]*3, lesson=dict(reset=dict(ratio=.62), always=dict(ratio=.78)))
           for _ in range(3)]
    report.choose(raw)
    selected = lambda name:[r["choice"][name]["action"] for r in raw]
    assert selected("carry") == ["reset", "always", "reset"]
    assert selected("reverse") == ["reset"]*3
    assert selected("always") == ["always"]*3
    raw[1]["lesson"]["always"]["ratio"] = .50
    report.choose(raw)
    assert selected("carry") == ["reset", "always", "always"]


def test_direct_feedback_has_no_later_image_inputs():
    rng = np.random.default_rng(42)
    w = rng.normal(size=(2, *motor.SHAPE))
    x = rng.normal(size=(19, 35))
    side = rng.normal(size=len(x))
    def play(s):
        features = motor.design(8.04, 2.13, np.ones(3), s)
        return motor.rates(x[:len(s)], features, w)
    out = play(side)
    for stop in (0, 3, 15):
        np.testing.assert_allclose(out[:, :stop], play(side[:stop]))
    for path in out:
        np.testing.assert_array_equal(path[:, :2], x[:, :2])
    with pytest.raises(ValueError):
        motor.rates(x, motor.design(8., 2., np.ones(3), side), w[..., :-1])


def test_first_change_uses_effective_rate_without_changing_subsequent_coefficients():
    from scripts.continual.context_reuse_impulse import impulse
    x = np.zeros((5, 35))
    x[:, 0] = 7.
    x[:, 2::11] = [17, -13, 3]
    y = impulse(x, [.45]*3)
    np.testing.assert_array_equal(x, y[0])
    np.testing.assert_array_equal(y[1, 0, 2::11], .75*np.array([7, -7, 3]))
    np.testing.assert_array_equal(y[1, 1:], x[1:])
    x[0, 1] = .1
    np.testing.assert_array_equal(impulse(x, [.45]*3)[1, 0, 2::11], .75*np.array([4, -4, 3]))


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def test_evidence_matches_earlier_public_records():
    from scripts.continual import context_reuse_play as study
    for panel, blocks in (("original", 8), ("varied", 6)):
        for g in range(blocks):
            rows = read(ROOT/f"{panel}-check-{g}.json.gz")["rows"]
            for r in rows:
                for role in study.MOTORS:
                    data, = read(study.source(panel, r["i"], role))
                    assert motor.observe(data["detections"]) == r["lesson"][role]
                    assert data["local_body"] == r["body"]
                    np.testing.assert_allclose(np.asarray(data["prefix"]["origin"][1:4])/motor.STEP, r["origin"])
                    assert r[role]["phases"][6] == r[role]["n"]
                    assert min(r[role]["high_phases"]) == r[role]["strong"]
    for i in range(48, 52):
        data, = read(study.source("original", i, "always"))
        assert not any(t["started"] for t in data["trace"])


def test_reconstruct_whole_histories_and_inputs():
    result = read(ROOT/"results.json.gz")
    for name, count in (("original", 8), ("varied", 6)):
        data = [read(ROOT/f"{name}-check-{g}.json.gz")["rows"] for g in range(count)]
        restored = report.panel(data)
        assert json.loads(json.dumps(restored, default=lambda x:x.tolist())) == result[name]
        assert all(r["choice"]["carry"]["source"] is None for r in restored["log"] if not r["stage"])
    assert result["original"]["stats"]["all"]["reset"]["n"] == 77
    for obj in (result, read(ROOT/"impulse.json.gz"), json.loads((ROOT/"fit.json").read_bytes())):
        for k, h in obj["pins"].items():
            assert not Path(k).is_absolute()
            assert sha256(Path(k).read_bytes()).hexdigest() == h


def test_mechanical_screen_retains_all_later_observations():
    item = read(ROOT/"impulse.json.gz")
    assert [r["i"] for r in item["rows"]] == list(range(48))
    for row in item["rows"]:
        if row["step"]:
            previous, current = np.array(row["step"])
            np.testing.assert_array_equal(current, np.floor(.75*previous+.5))
        else:
            np.testing.assert_array_equal(np.diff(row["n"], axis=1), 0)
        assert np.shape(row["n"]) == np.shape(row["rise"]) == (13, 2)
        for _, source in row["choice"].values():
            assert source is None or source < row["i"] % 6


def test_matched_motion_windows():
    from scripts.continual import context_reuse_motion as motion
    data = read(ROOT/"motion.json.gz")
    for k, panel in (("original", 48), ("varied", 24)):
        a = data[k]
        assert len(a["rows"]) == panel
        for r in a["rows"]:
            if not r["selected"]:
                assert r["marks"][0] == r["marks"][1]
            if not r["motion"][0]:
                assert r["motion"][1] is None
                continue
            for key in ("measured", "issued"):
                x, y = [d[key] for d in r["motion"]]
                assert x["seconds"] == y["seconds"]
                for record in (x, y):
                    assert len(record["axes"]) == 5
                    assert record["fast"] == sum(record["axes"])
    assert motion.plot({k:data[k] for k in ("original", "varied")}) == (ROOT/"encounters.svg").read_text()


def test_directional_reserve_on_observed_pairs():
    from scripts.continual import context_reuse_direction as direction
    data = json.loads((ROOT/"direction.json").read_bytes())
    for name, h in data["pins"].items():
        assert sha256(Path(name).read_bytes()).hexdigest() == h
    result = direction.compare(data["rows"])
    assert json.loads(json.dumps(result, default=lambda x:x.tolist())) == data["stats"]["all"]
    assert result["wrist_decreased"] == 21
    assert result["reset"]["reached"][2] == 15
    assert result["carry"]["reached"][2] == 21
    assert result["carry"]["issued"]["positive"][2] == 20
    assert result["carry"]["measured"]["positive"][2] == 12
