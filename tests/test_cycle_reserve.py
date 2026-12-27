import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import cycle_reserve as audit
from scripts.continual import cycle_reserve_model as model


@pytest.fixture(scope="module")
def report():
    return json.loads(gzip.decompress((audit.ROOT/"results.json.gz").read_bytes()))


def test_same_instant_excluded_and_gate_strict():
    t = np.arange(12)/30
    assert audit.preceding(t, .2) == 5
    assert audit.preceding(t, .2001) == 6
    good = dict(speed=.051, rise=.045)
    bad = dict(speed=.050, rise=.050)
    assert audit.powered([good, bad, good]) == 1
    assert audit.powered([good, bad, good], speed=-np.inf) == 3


def test_rapids_include_previous_cycle():
    assert model.rapid(np.array([0, 2, 4, 6, 4, 2])[:, None]) == [2]
    assert model.rapid(np.array([0, 2, 4, 6, 8, 6, 4, 2])[:, None]) == [0]
    assert model.rapid(np.zeros((7, 3))) == [0, 0, 0]


def test_cycle_angles_against_explicit_filter():
    old, _ = next(audit.panel(1787, set()))
    p = np.array(old["film"]["params"])
    n = 7
    time = np.tile(model.cycle.DURATION, n)
    command = np.random.default_rng(1798).normal(size=(n, 3))
    angles = np.array([a @ u for a, u in zip(model.position(p, n), command.T)]).T
    # Derivative of every wrapped position sample agrees with the independent rigid model.
    lever = model.cycle.levers(p)/audit.STEP
    speed = ((angles-np.roll(angles, 1, axis=0)) @ lever)/time
    direct = model.cycle.delivery(p, n, "rigid") @ command.T.ravel()
    np.testing.assert_allclose(speed, direct, atol=1.e-10)
    p[106] = 0
    tape = np.tile(np.column_stack([np.zeros(n), command+p[111:114], np.zeros(n)]), (5, 1))
    q = audit.measured(p, np.vstack([tape, tape[0]]))
    np.testing.assert_allclose(q[-n:]-q[0], angles.reshape(n, -1, 3)[:, -1], atol=1.e-12)


def test_relative_speed_derivative_and_reference_material():
    # Invert the compression balance directly, without the integrated inverse under test.
    from scipy.optimize import brentq
    q, d = model.damping()

    def rebound(s):
        b = s*d

        def gap(y):
            return np.log1p(-y)+y-np.log1p(b)+b

        y = brentq(gap, 0., .999999999)
        return (y/d-q*s)/(1+q)

    assert rebound(2.) == pytest.approx(1.24, abs=1.e-9)
    for n in model.PERIODS:
        result = model.demand(n, "combined")
        v = 9.81*n/60
        c = v+result["need"]
        assert rebound(c)+result["need"] == pytest.approx(v, abs=1.e-10)
        assert (rebound(c+.0001)-rebound(c-.0001))/.0002 == pytest.approx(result["k"], abs=1.e-8)


def test_map_eigenvalues_for_each_law():
    for n in model.PERIODS:
        for law in model.LAWS:
            m = model.demand(n, law)
            e, k = m["e"], m["k"]
            for a in np.linspace(*m["slope"], 4):
                b = (1+e)/model.G
                c = (1+k)*a
                matrix = np.array([[1., b], [c, e*k+b*c]])
                np.testing.assert_allclose(abs(np.linalg.eigvals(matrix)), np.sqrt(e*k), atol=1.e-7)


def test_full_replay_and_panel_split(report):
    files = set()
    ids = []
    for panel, hits in [(1787, 40), (1774, 32), (1765, 33)]:
        rows = [audit.audit(old, item) for old, item in audit.panel(panel, files)]
        ids.extend(r["seed"] for r in rows)
        packed = json.loads(json.dumps(rows, default=lambda a: a.tolist()))
        assert packed == report["panels"][str(panel)]["rows"]
        assert sum(r["powers"] for r in rows) == hits
    assert len(set(ids)) == 72
    assert {str(f) for f in files} <= set(report["pins"])
    assert all(sha256(Path(p).read_bytes()).hexdigest() == h for p, h in report["pins"].items())


def test_integer_witnesses_and_speed_bounds(report):
    setups = {r["seed"]: r for r in report["setups"]}
    assert len(setups) == 30
    for panel in (1787, 1765):
        for old, item in audit.panel(panel, set()):
            if item["seed"] not in setups:
                continue
            p = np.array(old["film"]["params"])
            row = setups[item["seed"]]
            for entry in row["curves"]:
                assert entry["window"] <= entry["point"] + 1.e-8
                for value in entry["slope"].values():
                    if value:
                        assert 0.1 <= value["phase"] <= .95
                        assert value["speed"] <= entry["point"]+1.e-8
            for law, result in row["laws"].items():
                assert (result["slope"] >= 1.) == ("status" in result)
                if "witness" not in result:
                    continue
                witness = result["witness"]
                n = result["period"]
                command = np.array(witness["commands"])
                assert np.all(command.sum(axis=0) == 0)
                assert abs(command+p[111:114]).max() <= 34
                assert abs(command).max() <= 34
                steps = command-np.roll(command, 1, axis=0)
                assert abs(steps).max() <= 8
                assert abs(steps-np.roll(steps, 1, axis=0)).max() <= 4
                check = model.Model(p, n).check(law, witness["j"], command)
                assert check["quiet"] == witness["quiet"]
                assert check["speed"] == pytest.approx(witness["speed"])


def test_short_cycle_bound_by_explicit_simplex():
    from scripts.continual.cycle_reserve_limits import quiet_ceiling
    from itertools import product
    n = 6
    f = np.random.default_rng(17981).normal(size=(10, 3, n))
    f -= f.mean(axis=2, keepdims=True)
    f = f.reshape(10, -1)
    # Enumerate all choices of one large step and its direction across three axes.
    speeds = []
    for options in product(range(2*n), repeat=3):
        du = np.ones((3, n))
        for i, v in enumerate(options):
            du[i, v % n] -= n
            if v >= n:
                du[i] *= -1
        speeds.append(f @ du.cumsum(axis=1).ravel())
    np.testing.assert_allclose(quiet_ceiling(f, n), np.max(speeds, axis=0))
    with pytest.raises(ValueError):
        quiet_ceiling(f, 8)


def test_active_quiet_witnesses_are_accelerating():
    from scripts.continual.cycle_reserve_active import Active
    for name in ("limits.json", "active.json"):
        data = json.loads((audit.ROOT/name).read_bytes())
        assert all(sha256(Path(p).read_bytes()).hexdigest() == h for p, h in data["pins"].items())
    selected = {t["seed"]: t for t in data["rows"]}
    assert len(selected) == 8
    for panel in (1787, 1765):
        for old, item in audit.panel(panel, set()):
            row = selected.get(item["seed"])
            if not row:
                continue
            assert row["quiet"]
            for j, trial in enumerate(row["trials"]):
                x = trial["witness"]
                m = Active(np.array(old["film"]["params"]), x["period"])
                w = m.check("lively", x["j"], np.array(x["commands"]))
                assert w["quiet"] == (j in row["quiet"])
                assert min(w["slopes"]) > 0
                assert w["range"][0] < w["need"]


def test_expiry_and_angle_window_on_all_panels():
    for panel in (1787, 1774, 1765):
        for old, item in audit.panel(panel, set()):
            stop = next((t["obs"]["now"] for t in item["trace"] if t["stopped"]), None)
            assert old["expiry"] == (round(stop*30) if stop is not None else None)
            assert len(old["film"]["tape"]) == 59
            if item["seed"] == 178410:
                p = np.asarray(old["film"]["params"])
                cycle = model.Model(p, 8)
                assert len(cycle.windows) == 22
                assert cycle.windows[1][-1]  # Window crosses the period boundary.
                for window in cycle.windows:
                    assert 12 <= window.sum() <= 15
