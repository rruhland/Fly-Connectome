"""CL1812 public clock, arm memory and independent trial checks. No simulator."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import bounce_discovery as motor, bounce_discovery_turns as turns
from scripts.continual import cycle_reserve as independent


def inputs(ratio=.75, interval=9.):
    def frame(i, n, flight, time):
        return dict(obs=dict(now=i/30), effect=dict(n=n, ratio=ratio if n else None,
                    request=dict(incoming=-9.81*flight/60, time=.5+time/30)),
                    choice=dict(ratio=ratio, originalH=1.5-i))
    return [frame(0, 0, interval, 2), frame(1, 1, interval, 2), frame(2, 1, interval, 2),
            frame(3, 1, 12, 2), frame(4, 2, 6, 12)]


def test_clock_uses_only_present_and_earlier_samples():
    x = inputs()
    switch, values = motor.clock(x)
    assert switch == 2
    for j in range(1, len(x)+1):
        start, prefix = motor.clock(x[:j])
        assert start == (2 if j > 2 else None)
        np.testing.assert_array_equal(prefix, values[:max(0, j-2)])
    assert values[0, 0] == pytest.approx(0.)
    assert values[1, 0] == pytest.approx(.75/9+.25/12)
    np.testing.assert_allclose(values[:, 1], [9, 9.75, 8.8125])
    _, held = motor.clock(x, renew=False)
    np.testing.assert_allclose(held[:, 0], np.arange(3)/9)
    np.testing.assert_allclose(held[:, 2], np.exp(-np.arange(3)/5))


def test_clock_initial_decision_stays_off():
    x = inputs(interval=7.999)
    assert motor.clock(x)[0] is None
    assert motor.clock(inputs(interval=8))[0] == 2
    assert motor.clock(inputs(.71))[0] is None
    for t in x:
        t["effect"]["request"] = None
    assert motor.clock(x)[0] is None


def test_equal_three_tap_sums_distinguishable_at_flight_frequency():
    w = np.eye(3, 8)
    assert np.all(w[:, :3].sum(1) == 1)
    effect = motor.design(np.array([[0., 8., 1.]]), w)[0]
    np.testing.assert_allclose(effect[:, 3], [2**-.5, 0., -2**-.5], atol=1e-10)
    np.testing.assert_allclose(effect[:, 4], [2**-.5, 1., 2**-.5], atol=1e-10)


def test_recursive_update_equals_joint_batch_solve():
    rng = np.random.default_rng(1809)
    u = np.cumsum(rng.integers(-5, 6, (12, 3)), axis=0)
    q = np.cumsum(rng.integers(-3, 4, (12, 3)), axis=0)*motor.STEP
    p = rng.normal(size=(24, 10))
    cov = np.eye(24)+p@p.T
    w = rng.normal(size=24)
    memory = np.r_[w, cov.ravel()]
    estimate = motor.response(memory, u, q)
    prior = np.linalg.inv(cov)
    x = np.zeros((11, 3, 24))
    for j, du in enumerate(np.diff(u, axis=0)):
        for i in range(3):
            for k in range(8):
                if j+k < len(x):
                    x[j+k, i, 8*i+k] = du[i]*motor.STEP
    x = x.reshape(-1, 24)
    expected = np.linalg.solve(prior + x.T@x, prior@w + x.T@np.diff(q, axis=0).ravel())
    np.testing.assert_allclose(estimate.ravel(), expected, atol=1.e-10)
    np.testing.assert_array_equal(memory, np.r_[w, cov.ravel()])
    with pytest.raises(ValueError):
        motor.response(memory, u[1:], q)


def test_guard_fields_and_shared_rate_coefficients():
    x = np.arange(175.).reshape(5, 35)
    j, rows = motor.clock(inputs())
    b = motor.design(rows, np.eye(3, 8))
    w = np.arange(2*motor.N).reshape(2, -1)
    for i, result in enumerate(motor.controls(x, j, b, w)):
        np.testing.assert_array_equal(result[:, :2], x[:, :2])
        np.testing.assert_array_equal(result[:j], x[:j])
        np.testing.assert_allclose(result[j:, 2::11], b@w[i, :9])
        for slot in range(3):
            k = 3+11*slot
            np.testing.assert_array_equal(result[j, k:k+6], w[i, 9:])
            assert not result[j:, k+6:k+10].any()
    np.testing.assert_array_equal(motor.controls(x, None, None, w)[1], x)


def test_rapid_counts_ignore_small_movement_and_count_second_turn():
    v = np.array([1., -1., .099, 0., 1., .099, 0., 0., -1.])
    assert list(turns.events(np.r_[0., np.cumsum(v)][:, None])) == [(5, 0)]


def load(name):
    content = (turns.ROOT/name).read_bytes()
    return json.loads(gzip.decompress(content) if name.endswith(".gz") else content)


@pytest.fixture(scope="module")
def panels():
    return load("fit.json"), load("results.json.gz"), load("play.json.gz"), load("turns.json")


def test_all_historical_input_pins(panels):
    for d in panels:
        for path, expected in d["pins"].items():
            assert sha256(Path(path).read_bytes()).hexdigest() == expected


def test_exposures_and_eligibility(panels):
    fit, screen, play, _ = panels
    assert len(fit["records"]) == 80
    assert sum(r["switch"] is not None for r in fit["records"]) == 47
    assert len(fit["average"]["log"]) == len(fit["individual"]["log"]) == 48
    assert len(screen["holds"]) == 4 and len(screen["rows"]) == 224
    assert len(play["rows"]) == 24 and all(r["level"] is None for r in play["rows"][-4:])
    seen = {r["seed"] for r in fit["records"]+screen["rows"]}
    for i, r in enumerate(play["rows"][:20]):
        assert r["seed"] == 181201+i and r["seed"] not in seen and r["offer"] == 0


def test_replayed_references_and_postexpiry_measurements(panels):
    _, screen, _, _ = panels
    rows = [r for r in screen["rows"] if r["panel"] == 1787]
    for (prior, _), r in zip(independent.panel(1787, set()), rows, strict=True):
        assert r["seed"] == prior["film"]["seed"]
        for role, slot in r["slots"].items():
            baseline = "ordinary_fixed" if role.endswith("_fixed") else "ordinary"
            at = r["onset"]+r["switch"] if r["switch"] is not None else None
            assert slot["issued"][:at] == r["slots"][baseline]["issued"][:at]
            q = independent.measured(np.array(prior["film"]["params"]), np.array(slot["issued"]))
            np.testing.assert_allclose(q, slot["measured"], atol=1e-8, rtol=0.)


def test_unchanged_weak_activations_and_displacements(panels):
    _, screen, _, _ = panels
    t = screen["panels"]["pooled"]
    assert t["weak"]["individual"]["enabled"] == 0
    assert t["all"]["individual"]["hits_vs"]["ordinary"] == dict(
        lost=12, gained=24, net=12, omit=10, lost_openings=0)
    assert t["all"]["individual"]["hits"] == t["all"]["average"]["hits"] == 298


def test_outcomes_under_each_own_camera(panels):
    _, _, play, _ = panels
    for i, row in enumerate(play["rows"][:20]):
        for mode, key in (("prior", "ordinary"), ("active", "individual"),
                          ("average", "average"), ("frozen", "individual_fixed")):
            t = row["slots"][key]
            raw, = load(f"{mode}-{i}.json.gz")
            active = [c for c in raw["contacts"][1:] if c["time"] < t["deadline"]]
            assert t["hits"] == independent.powered(active)
            assert t["high"] == independent.powered(active, .05)
            assert t["rises"] == independent.powered(active, speed=-np.inf)
            assert t["floor"] == min(t["phases"]) and t["strong"] == min(t["high_phases"])
            assert t["phases"][6] == t["hits"] and t["high_phases"][6] == t["high"]
            trace = raw["trace"][16:]
            assert sum(bool(s["choice"]) for s in trace) == t["decisions"]
            np.testing.assert_allclose([s["issued"] for s in trace], np.asarray(t["issued"])*motor.STEP)


def test_turn_attribution_matches_independent_counts(panels):
    _, screen, play, diagnostics = panels
    for label, totals in (("films", screen["panels"]["pooled"]["all"]), ("responsive", play["full"]["all"])):
        for name, data in diagnostics[label].items():
            for channel, part in data.items():
                assert np.sum(part["counts"]) == sum(part["axes"]) == totals[name][channel]["pitch"]
