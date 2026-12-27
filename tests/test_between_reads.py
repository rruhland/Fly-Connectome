"""Tests for CL1746 mechanics, evidence boundaries and saved summary."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import between_reads as study
from scripts.continual import between_reads_hold as hold
from scripts.continual import between_reads_score as score


def saved(name):
    data = json.loads(gzip.decompress((score.ROOT/name).read_bytes()))
    for key, val in data["pins"].items():
        assert sha256(Path(key).read_bytes()).hexdigest() == val
    return data


def test_interpolation_is_causal_and_preserves_encoder_samples():
    film = study.load_archive()["1736"][2]["both"]["film"]
    u, p = np.array(film["tape"]), np.array(film["params"])
    p[106] = 0  # isolate changes of the nominal path
    j = 12
    v = u.copy()
    v[j:, 1:4] -= 1
    with study.runtime() as simulate:
        baseline = simulate(p, u, "base", True)
        for path in score.PATHS:
            x = simulate(p, u, path, True)
            y = simulate(p, v, path, True)
            # Four 1/600 s intervals finish before the 7 ms write.
            np.testing.assert_array_equal(x[:20*j+5], y[:20*j+5])
            assert np.any(x[20*j+5:, 1:4] != y[20*j+5:, 1:4])
            np.testing.assert_array_equal(x[::20, :5], baseline[::20, :5])
            np.testing.assert_array_equal(x[:, [0, 4]], baseline[:, [0, 4]])
            if path in ("ahead", "behind"):
                # This path cannot respond to u[j] before 32 ms.
                np.testing.assert_array_equal(x[:20*j+20], y[:20*j+20])
                a = x[:20*j+20, 1:4].reshape(-1, 20, 3)
                b = baseline[:20*j+20, 1:4].reshape(-1, 20, 3)
                delta = np.diff(b, axis=1)
                assert np.all(np.diff(a, axis=1)*delta >= -1e-12)
                assert np.all(abs(a-b) <= abs(delta[:, :1])*19.2/16 + 1e-12)
        with pytest.raises(ValueError):
            simulate(p[:-1], u, "base")
        with pytest.raises(ValueError):
            simulate(p, u, "other")


def test_unchanged_pair_does_not_guarantee_a_quiet_face():
    x = np.zeros((301, 8))
    assert score.hold(x)["first"] == dict(at=1/30, excursion=0, speed=0, flag=False)
    x[20:81, 7] = np.arange(61)*.025
    event = score.hold(x)["first"]
    assert event["flag"] and event["excursion"] == 1.5 and event["speed"] < 50
    x[:, 0] = np.minimum(np.arange(301), 220)*score.TICK
    assert score.hold(x)["first"]["at"] == .4
    x[240:, 0] += score.TICK
    assert score.hold(x)["first"] is None


def test_simulation_matches_saved_contact_and_film_grades():
    rows = saved("results.json.gz")
    assert score.summarize(rows["rows"]) == rows["summary"]
    assert len(rows["rows"]) == 216
    assert max(r["contact_error"] for r in rows["rows"]) < 1e-7
    assert max(p["error"] for r in rows["rows"] for g in r["trials"].values()
               for p in g.values()) < 1e-9
    earlier = rows["summary"]["1736"]["grades"]["native"]["hits"]["comparison"]
    assert earlier["gain"] == 3 and earlier["survive"] == 2 and earlier["affected"] == [172603]
    newer = rows["summary"]["1737"]["grades"]["native"]["hits"]["comparison"]
    assert newer["advantage"] == [1, 1, 0, 0]
    holds = [r["motion"]["base"]["hold"] for r in rows["rows"] if r["stop"] is not None]
    assert len(holds) == 202 and sum(h["first"]["flag"] for h in holds) == 173


def test_public_read_times_and_vibration_state():
    z = np.zeros((18, 3))
    fits = hold.Monitor()
    fallback = fits.predict(z, 16, [])
    assert fallback["risk"]["visible"] is None and fallback["risk"]["carry"] == 0
    with pytest.raises(ValueError):
        fits.predict(z, 16, [(17/30, 270, 76)])
    with pytest.raises(ValueError):
        fits.predict(z, 18, [])
    # Exact response to a one-read ramp then a held encoder. The change
    # to zero velocity at the final sample contributes to future motion.
    t = .103
    w = hold.FREQ[0]
    expected = lambda x: np.exp(-.2*w*x)*np.sin(w*x)/w
    assert hold.modes([0., 1.], [t])[0, 0] == pytest.approx(30*(expected(t-1/30)-expected(t)))


def test_hold_readouts_and_matched_rigid_control():
    data = saved("hold.json.gz")
    records = data["rows"]
    for roster, actors in data["summary"].items():
        for name, result in actors.items():
            assert result == hold.summary([r for r in records if r["roster"] == roster
                                           and r["player"] == name])
    summary = hold.summary(records)["all"]
    assert summary["carry"]["n"] == 197 and summary["carry"]["flagged"] == 168
    assert summary["rigid_path"]["misses"] == 162
    assert sum(r["status"] == "extended" for r in records) == 5
    assert sum(r["rigid"] > 1 for r in records if r["status"] == "extended") == 0
    assert sum(r.get("sufficient", False) for r in records) == 192


def test_base_replays_every_contact_at_all_release_offsets():
    from scripts.continual import drop_timing, sliding_impact

    compared = 0
    with sliding_impact.runtime() as original, study.runtime() as variant:
        for roster, cases in study.load_archive().items():
            for row in cases:
                for name in score.actors(roster):
                    film = row[name]["film"]
                    commands = np.array(film["tape"], dtype=float)
                    for offset in range(-6, 7):
                        p = drop_timing.desynchronize(film["params"], offset)
                        expected = original(p, commands[None])[0]
                        actual = variant(p, commands, "base")
                        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)
                        compared += 1
    assert compared == 216*13
