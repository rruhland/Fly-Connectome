"""CL1887. Causal observations, intervention limits and uncertainty about transfer."""
from pathlib import Path
import json

import numpy as np
import pytest

from scripts.continual import subread_velocity as sensor
from scripts.continual import subread_velocity_replay as replay
from scripts.continual import subread_velocity_score as score
from scripts.continual import subread_velocity_menu as menu


def test_streaming_fit_matches_signed_projection():
    d = np.array([[1, 0, 2], [0, -2, 1], [1, 3, 4]])
    positions = np.vstack([np.zeros(3), np.cumsum(d, axis=0)])
    rates = d*.8
    fit = sensor.VelocityFit()
    assert fit.estimate == 0.
    assert fit.observe(np.zeros(3), np.ones(3)) == 0.
    for change, v in zip(d, rates, strict=True):
        assert fit.observe(change, v) == pytest.approx(-.2)
    np.testing.assert_allclose(sensor.observe(positions, rates), -.2)
    np.testing.assert_array_equal(sensor.observe(positions, d), 0.)


def test_malformed_observations_do_not_modify_estimate():
    fit = sensor.VelocityFit()
    fit.observe([1, 1, 1], [1, 2, 3])
    saved = vars(fit).copy()
    for v in ([1, 2], [1, 2, np.nan], [1, 2, np.inf], [[1, 2, 3]]):
        with pytest.raises(ValueError):
            fit.observe(np.ones(3), v)
    assert vars(fit) == saved
    with pytest.raises(ValueError):
        sensor.observe(np.ones((3, 3)), np.ones((3, 3)))
    with pytest.raises(ValueError):
        sensor.classify(0., [0., np.nan, 1.])
    np.testing.assert_array_equal(sensor.classify([0., .5, -1., 1.], [0., -1., 1.]), [0, 0, 1, 2])


def test_no_future_target_can_alter_a_delivered_prefix():
    f = replay.read(replay.EARLY)["rows"]["1736"][0]["both"]["film"]
    p = np.asarray(f["params"])
    u = np.array(f["tape"], float)
    first = replay.Trace(p, u)
    start = f["start"]
    k = 5
    u[start+k:, 1:4] = -u[start+k:, 1:4]
    revised = replay.Trace(p, u)
    t = np.arange(len(u)*20+1)/20
    for path in replay.PATHS:
        a, b = first.at(t, path), revised.at(t, path)
        np.testing.assert_array_equal(a[t <= start+k], b[t <= start+k])
        assert np.any(a != b)
        assert replay.observations(first, path, start, k) == replay.observations(revised, path, start, k)
    with pytest.raises(ValueError):
        first.at(np.array([-1.]), "base")
    with pytest.raises(ValueError):
        first.at(t, "unknown")


def test_sensor_extremes_and_half_interval_phase():
    p = np.zeros(142)
    p[31:58] = 1.
    p[58:106:4] = np.arange(12)
    u = np.zeros((9, 5))
    u[:, 1:4] = np.arange(9)[:, None]*8
    trace = replay.Trace(p, u)
    t = np.arange(10, dtype=float)
    base = trace.at(t, "base")
    values = []
    for path in replay.PATHS:
        np.testing.assert_allclose(trace.at(t, path), base)
        v = replay.observations(trace, path, 2, 5)
        assert v["full"] == v["position"] == 0.
        values.append(v)
    assert values[1]["16"] < values[2]["16"]
    assert values[1]["age16"] > values[2]["age16"]
    assert np.ptp([v["instantaneous"] for v in values]) < 1.e-8
    np.testing.assert_array_equal(replay.quantize(np.array([-.51, -.5, .5, .51])), [-1, 0, 1, 1])


def test_legal_target_touches_only_one_entry():
    tape = np.zeros((11, 5))
    e = dict(r={"start": 3}, stop=9, origin=np.zeros(3), tape=tape,
             x=np.tile([4., 0.], (6, 1)))
    variants = replay.menu(e, 3)
    assert len(variants) == 7 and list(replay.menu(e, 5)) == ["keep"]
    for action, u in variants.items():
        if action == "keep":
            continue
        a, sign = map(int, action.split(":"))
        assert u[6, a] == sign
        assert np.count_nonzero(u) == 1
    e["x"][:, 0] = 1.
    assert list(replay.menu(e, 3)) == ["keep"]  # Two counts to reverse immediately.
    e["x"][:, 0] = 8.
    tape[6:, 1] = 5.
    assert replay.eligible(tape, 3, 9, e["origin"], e["x"])
    e["x"][3, 1] = .1
    assert not replay.eligible(tape, 3, 9, e["origin"], e["x"])


def test_rank_ties_and_value_of_information():
    assert score.rank([1, 1], [1, 1]) == .5
    assert score.rank([1, 1], [0, 1]) == .75
    tied = np.array([[1, 2, 0], [2, 2, 1], [0, 1, 1]])
    opposing = np.array([[1, 2, 0], [2, 1, 1], [0, 1, 1]])
    assert score.possible(tied) and not score.possible(opposing)
    assert menu.best(tied) == menu.best(tied, np.arange(3)) == 5
    assert menu.best(opposing) == menu.best(opposing, np.array([1, 1, 0])) == 4
    assert menu.best(opposing, np.array([1, 0, 1])) == 5
    assert score.distinguish({"common": False, "scores": opposing}, [1, 0, 1, 0])
    assert not score.distinguish({"common": False, "scores": opposing}, [1, 1, 0, 0])


def verified(path):
    obj = replay.read(path)
    for source, expected in obj["pins"].items():
        assert replay.digest(Path(source)) == expected
    return obj


def test_saved_screen_and_requirements():
    result = score.summarize(verified(replay.DATA)["rows"])
    assert result == json.loads(score.SUMMARY.read_text())
    assert result["advance"]["proceed"] is False
    assert result["short"]["powers"]["total"] == [9, 9, 8, 9]
    assert result["short"]["powers"]["changed"] == [188413]
    held = result["short"]["5"]
    assert held["n"] == 21
    assert held["conditions"]["16"]["auc"] > .95
    assert held["conditions"]["age16"]["auc"] < .05
    assert held["conditions"]["full"]["auc"] == .5
    assert held["probes"]["gain"] == [0]*4


def test_saved_counterfactuals_include_all_offers():
    data = verified(menu.MENU)
    result = menu.summarize(data["rows"])
    assert result == json.loads(menu.SUMMARY.read_text())
    for cut in menu.CUTS:
        rows = [r for r in data["rows"] if r["cut"] == cut]
        assert len(rows) == 24
        assert result[str(cut)]["45"]["original"] == [9, 9, 8]
        for r in rows:
            for metric in r["scores"]:
                y = np.asarray(metric)
                assert set(r["index"]) == set(range(y.shape[1]))
                assert y.shape[0] == 3
                lower, upper = menu.best(y), menu.best(y, np.arange(3))
                assert all(lower <= menu.best(y, np.array(c)) <= upper for c in r["classes"].values())


def test_shared_index_transfer_and_hindsight_disclosure():
    from scripts.continual import subread_velocity_audit as audit
    label = json.loads(audit.SUMMARY.read_bytes())
    assert label["source"] == replay.digest(menu.MENU)
    by_cut = audit.calculate(replay.read(menu.MENU))
    assert by_cut == label["by_cut"]
    assert by_cut["5"]["simultaneous_maxima"] == [346, 741, 742]
    assert by_cut["5"]["best_assignments"]["346"]["source"]["request"] == [1, 0, 2, 2]
    assert by_cut["5"]["best_assignments"]["741"]["powers"] == [[11, 11, 11], [7, 7, 8]]
    assert by_cut["5"]["best_assignments"]["742"]["delta"] == by_cut["5"]["best_assignments"]["346"]["delta"]
    assert by_cut["0"]["best_assignments"]["118"]["source"] == {"seed": 181340, "shift": 0}
