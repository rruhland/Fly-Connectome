"""CL2005. Matched calibration, delayed updates and retained evidence."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import small_retain as memory
from scripts.continual import small_retain_panel as panel
from scripts.continual import small_retain_pilot as pilot
from scripts.continual import small_retain_report as report
from scripts.continual import small_retain_trial as trial
from scripts.continual.small_retain_pilot import ROOT, earlier


@pytest.fixture(scope="module")
def sample():
    return earlier.load(ROOT/"pilot.json.gz")


@pytest.fixture(scope="module")
def original(sample):
    return memory.curve.observation.Reading(**sample["games"]["both_blend"][0][0]["reading"])


@pytest.fixture(scope="module")
def calibration(sample):
    x = np.asarray(sample["encoder"][:1])
    u = report.single.setup.prefix(trial.fit.work.selected())[:, :12, 1:4]
    policy = trial.fit.policy()
    value = memory.Calibration.observe(policy, x, u)
    np.testing.assert_allclose(policy.calibrate(x, u)[0], value.weights)
    assert value.timing==sample["calibration"][0]
    return value


def agent(source, calibration):
    return memory.Memory(trial.live.prior.player("curve"), source, "blend", calibration)


def test_rolling_records_and_no_information(calibration, original):
    first = []
    for k in ("material", "both", "latest", "frozen"):
        a = agent(k, calibration)
        a.complete(None)
        w, state = a.read()
        np.testing.assert_array_equal(state, memory.ZERO)
        np.testing.assert_array_equal(w, calibration.weights)
        a.complete(original)
        first.append(a.read())
    np.testing.assert_array_equal(first[3][0], calibration.weights)
    assert first[0][1][2]==calibration.timing
    assert first[1][1][2]!=calibration.timing
    assert first[0][1][3]==first[1][1][3]
    np.testing.assert_array_equal(first[1][0], first[2][0])
    with pytest.raises(ValueError):
        agent("prior", calibration)
    with pytest.raises(ValueError):
        agent("both", None)


def test_only_timing_changes_when_lag_changes(calibration, original):
    for k in ("material", "both", "latest"):
        x, y = agent(k, calibration), agent(k, calibration)
        x.complete(original)
        y.complete(replace(original, lag=(1.1, 0., 1.1)))
        a, u = x.read()
        b, v = y.read()
        np.testing.assert_array_equal(u[[0, 1, 3]], v[[0, 1, 3]])
        assert np.array_equal(a, b)==(k=="material")


def test_reset_and_public_memory_restoration(calibration, original):
    x = agent("both", calibration)
    x.complete(original)
    saved = x.motor.save()
    y = agent("both", calibration)
    y.motor.restore(saved)
    for a, b in zip(x.read(), y.read(), strict=True):
        np.testing.assert_array_equal(a, b)
    x.complete(replace(original, lag=(1., 1., .7)))
    assert not np.array_equal(x.read()[0], y.read()[0])
    y.complete(replace(original, lag=(1., 1., .7)))
    np.testing.assert_array_equal(x.read()[0], y.read()[0])


def test_paired_perturbations_and_source_restoration():
    base = panel.change()
    p = np.asarray(base["params"]).reshape(8, 3, 9, 192)
    for j in (1, 2):
        np.testing.assert_array_equal(p[:, 0, :3], p[:, j, :3])
        np.testing.assert_array_equal(p[:, 0, 6:], p[:, j, 6:])
        np.testing.assert_array_equal(p[:, 0, :, 115:121], p[:, j, :, 115:121])
    for block in (slice(31, 107), slice(128, 138), slice(144, 192)):
        np.testing.assert_array_equal(p[:, 0, 3:6, block], p[:, 2, 3:6, block])
    np.testing.assert_array_equal(p[:, 1, 3:6, 109], p[:, 2, 3:6, 109])
    assert np.all(p[:, 0, 3:6, 109]!=p[:, 2, 3:6, 109])
    hold = np.asarray(base["camera"]).reshape(8, 3)
    assert (hold==hold[:, :1]).all()


def test_no_simulation_objects_in_memory():
    import ast
    import inspect
    source = ast.parse(inspect.getsource(memory))
    deps = {n.name for s in ast.walk(source) if isinstance(s, (ast.ImportFrom, ast.Import))
            for n in s.names}
    assert deps=={"numpy", "dataclass", "speed_curve_memory", "rebound_error",
                  "small_excursion_predict"}


def test_history_totals_cluster_once():
    r = report.aggregate(np.array([[2, 1], [1, 1], [1, 0], [-2, 0]]), [0, 0, 1, 1], True)
    np.testing.assert_array_equal(r["per_history"], [5, -1])
    assert r["net"]==4 and r["omit_best"]==-1


def test_reproduce_ordinary_controller(sample):
    import cv2
    cv2.setNumThreads(1)
    world = sample["roster"]
    j = 0
    scene = world["camera"][j]
    p = np.asarray(world["params"][j])
    prior = trial.live.prior.player("curve")
    for i, row in enumerate(sample["games"]["prior"][j]):
        empty = trial.live.render.empty(p[i], scene+i, scene, False)
        record = trial.live.trial(prior.weights(), trial.fit.work.steering(),
                                  prior.estimate().values(), "all", empty, 0., p[i],
                                  scene+i, scene, False, "paired")
        for key in ("command", "measured", "power", "strict", "hits"):
            assert record[key]==row[key]
        prior = trial.live.prior.advance(prior, {"reading":record["supported"]})


def test_all_locked_histories():
    assert panel.LOCK.read_text()==panel.pins()
    assert earlier.encode(panel.rosters())==earlier.encode(earlier.load(ROOT/"roster.json.gz"))
    summary = earlier.load(ROOT/"report.json.gz")
    for name in panel.MODES:
        data = earlier.load(ROOT/f"{name}.json.gz")
        assert data["lock"]==sha256(panel.LOCK.read_bytes()).hexdigest()
        games = data["games"]
        assert tuple(games)==panel.MODES[name]
        for k, group in games.items():
            for i, game in enumerate(group):
                if k in ("material", "both", "frozen", "latest"):
                    assert game[0]["command"]==games["both"][i][0]["command"]
                for j, row in enumerate(game):
                    if j:
                        assert row["before"]==game[j-1]["after"]
                    if k in ("frozen", "stationary"):
                        assert row["before"]==row["after"]
                    trial.live.replay.verify(row)
            r = summary["scores"][name]["all"]["after"]["scores"][k]
            assert r["powers"]==sum(row["power"] for game in group for row in game[1:])
            assert r["total50"]==sum(row["strict"] for game in group for row in game[1:])
        if name=="change":
            for group in games.values():
                for i in range(0, len(group), 3):
                    assert group[i][:3]==group[i+1][:3]==group[i+2][:3]


def test_weak_selected_examples():
    from scripts.continual import small_retain_weak as weak
    d = earlier.load(ROOT/"weak.json.gz")
    cases = d["roster"]["cases"]
    assert len(cases)==24 and sum(r["original"] for r in cases)==2
    assert earlier.encode(weak.roster())==earlier.encode(d["roster"])
    for h in weak.SOURCES:
        at = [j for j,r in enumerate(cases) if r["i"]==h]
        q = np.asarray(d["encoder"])[at]
        np.testing.assert_array_equal(q, np.broadcast_to(q[0], q.shape))
    assert all(sha256(Path(k).read_bytes()).hexdigest()==v
               for k,v in d["pins"].items())
