"""The optical model and historical checks run without court setup."""
import json
from xml.etree.ElementTree import parse

import numpy as np
import pytest

from scripts.continual import table_horizon as model
from scripts.continual import table_horizon_direct as direct
from scripts.continual import table_horizon_crossing as crossing
from scripts.continual import table_horizon_score as score
from scripts.continual import table_horizon_grid_score as grid
from scripts.continual.table_horizon_grid import GRID
from scripts.continual.table_horizon_crossing import source, ROOT


def test_tracking_uses_most_recent_first_and_only_past():
    rng = np.random.default_rng(1802)
    path = rng.normal(size=(240, 5)).cumsum(0)
    truth = rng.normal(size=(5, 8))*.1
    angles = model.prediction(path, truth)
    assert np.array_equal(angles[:8], path[:8])
    assert np.allclose(angles[8], path[8] + (np.diff(path[:9], axis=0)[::-1].T*truth).sum(1))
    mem = model.Tracking()
    mem.observe(angles, path)
    assert mem.n == 232
    np.testing.assert_allclose(mem.weights(), truth, atol=5.e-6)
    path[100:] += 3
    np.testing.assert_array_equal(model.prediction(path, truth)[:100], angles[:100])


def test_tracking_rejects_mismatched_streams():
    mem = model.Tracking()
    with pytest.raises(ValueError):
        mem.observe(np.zeros((70, 5)), np.zeros((71, 5)))
    mem.observe(np.ones((8, 5)), np.zeros((8, 5)))
    np.testing.assert_array_equal(mem.weights(), np.zeros((5, 8)))


def test_response_superposes_disjoint_observations():
    rng = np.random.default_rng(58)
    samples = [(rng.normal(size=(n, 5)), rng.normal(size=(n, 5))) for n in (12, 38, 48)]
    a, b = model.Tracking(), model.Tracking()
    for case in samples:
        a.observe(*case)
    for case in reversed(samples):
        b.observe(*case)
    np.testing.assert_allclose(a.weights(), b.weights(), atol=1.e-12)


def test_endpoint_matches_path_at_actual_integer_read():
    weights = np.random.default_rng(21).normal(size=(5, 8))*.08
    v = np.array([[.015, -.01, .018, -.032, .03]])
    u = -.9*v
    last, ref = -.5*v[0], np.zeros(5)
    midpoint = np.array([[2.25, 3.5, 4., 5., 5.75]])
    tick = np.array([[22.]])
    limits = np.repeat(np.array([[.08], [-2.], [2.]]), 5, 1)
    goal, measured, speed = model.endpoint(ref, last, tick, u, v, midpoint, weights)
    tape = model.trajectory(ref, last, 38, tick[0], u[0], v[0], midpoint[0], limits)
    path = model.references(ref, tape, limits)
    np.testing.assert_allclose(goal[0], path[22], atol=1.e-12)
    np.testing.assert_allclose(measured[0], model.prediction(path, weights)[22], atol=1.e-12)
    assert np.allclose(tape[27:], 0.) and np.max(abs(tape)) < .8
    assert np.linalg.norm(speed - v) > 0


def test_boundaries_and_missing_timing():
    q = np.arange(60.).reshape(12, 5)
    assert model.interpolate(q, 11.) is None
    assert model.interpolate(q, 7.5) is None
    at, velocity = model.interpolate(q, 10.5)
    np.testing.assert_allclose(at, (q[-1]+q[-2])/2)
    np.testing.assert_allclose(velocity, 5.)
    proposal = dict(radius=.055, exit=.60, depth=.002)
    assert not model.substitute(.076, proposal)
    assert model.substitute(.07601, proposal)
    assert not model.substitute(.10, dict(proposal, exit=.601))


def test_readout_redistributes_only_if_necessary():
    slope = np.array([[3.], [1.]])
    z, stop = np.zeros(2), np.ones(2)
    def read(y, mode):
        return direct.readout(z, slope, np.array([y]), -stop, stop, mode)
    assert np.array_equal(read(-1., False)[0], read(-1., True)[0])
    clip, _ = read(-5., False)
    fixed, n = read(-5., True)
    assert n == 1 and fixed[0] == 1. and 1. > fixed[1] > clip[1]
    np.testing.assert_array_equal(read(20., True)[0], -stop)


def test_crossing_interpolates_in_face_plane_and_abstains():
    poses = np.tile([0., 0., 0., 0., 1., 0.], (2, 1))
    ball = np.array([[.06, .046, 0.], [.12, .006, 0.]])
    assert crossing.gap(ball, poses, np.zeros(3)) == pytest.approx(.09)
    assert crossing.gap(ball[::-1], poses, np.zeros(3)) is None


def test_memory_reissued_from_chosen_trajectory_only():
    trials = source.read(score.OUT)
    old = source.read(source.TEST)["rows"]
    score.recheck(trials, old, source.read(source.PRACTICE)["games"])
    assert len(trials["rows"]) == 228
    p = score.summary(trials["rows"], old)
    assert p == json.loads(score.OUTPUT.read_bytes())["panels"]["all"]
    assert p["early"]["stable"] == 168
    assert p["update"]["miss_stable"] == p["ideal"]["miss_stable"] == [135]
    for role in ("update", "ideal"):
        assert sum(trials["rows"][135]["details"][role]["grid"]) == 41


def test_direct_interventions_and_authorized_reads():
    direct_data = source.read(crossing.INPUT)
    rows = [r for r in direct_data["rows"] if "details" in r]
    assert len(rows) == 71 and sum(r["panel"] == 914 for r in rows) == 33
    for r in rows:
        assert np.max(abs(np.asarray(r["rates"]))) <= .8
        assert all(len(v) == 1+len(direct.ROLES) for v in r["wins"])
        assert r["details"]["carry"]["use"]
        if r["leg"] == 1:
            assert r["n"]["reset"] == direct_data["initial"]
    scores = json.loads((ROOT / "direct-results.json").read_bytes())["panels"]["all"]
    assert scores["carry"]["vs_early"]["nominal"] == dict(gained=[], lost=[7, 19, 35, 149, 221])
    assert scores["freeze"]["legal"] == scores["reset"]["legal"]
    assert scores["legacy"]["missed"] == [127, 135, 192]


def test_static_crossing_retains_all_choices():
    d = json.loads(crossing.OUT.read_bytes())
    assert len(d["rows"]) == 228 and d["grid"] == [135]
    for r in d["rows"]:
        assert len({r["chosen"][role] for role in ("carry", "reset", "freeze", "static", "blind")}) == 1
        for role, distance in r["distances"].items():
            assert r["chosen"][role] == (distance is not None and distance > .096)


def test_fixed_movement_ceiling_prevents_switching_inside_grid():
    wins = [[k < 21, k >= 21, k == 20] for k in range(41)]
    rows = grid.records([dict(k=1, panel=914, id=1, leg=1, wins=wins, choose=True)])
    detail = grid.summarize(rows)
    assert detail["ceilings"]["direct"]["total"] == 21
    assert detail["ceilings"]["direct"]["full"] == 0
    assert detail["stats"]["crossing"]["total"] == 20


def test_grid_matches_initial_height_trials():
    rows = json.loads(GRID.read_bytes())["rows"]
    direct_data = source.read(crossing.INPUT)["rows"]
    trials = source.read(score.OUT)["rows"]
    assert len(rows) == len({r["k"] for r in rows}) == 71
    for row in rows:
        a, b = direct_data[row["k"]], trials[row["k"]]
        assert len(row["wins"]) == 41
        for i, h in enumerate((20, 0, 40)):
            assert row["wins"][h] == [a["wins"][i][0], a["wins"][i][-1], b["wins"][i][3]]
    overall = json.loads(grid.OUTPUT.read_bytes())["full"]
    assert overall == grid.summarize(grid.records(rows))
    assert parse(grid.FIGURE).getroot().tag.endswith("svg")


def test_sources():
    for path in (score.OUT, crossing.INPUT, crossing.OUT, GRID, grid.OUTPUT):
        archive = source.read(path) if path.suffix == ".gz" else json.loads(path.read_bytes())
        assert all(source.digest(f) == h for f, h in archive["pins"].items())


def test_nominal_updates_end_before_next_historical_decision():
    old = source.read(source.TEST)["rows"]
    for panel, path in source.HISTORY.items():
        games = source.read(path)["games"]
        rows = [r for r in old if r["panel"] == panel]
        assert [r["game"] for r in rows] == sorted(r["game"] for r in rows)
        for a, b in zip(rows, rows[1:]):
            if a["game"] == b["game"]:
                requests = games[a["game"]]["requests"]
                now = requests[a["leg"]]["tick"] - a["lead"]
                next_tick = requests[b["leg"]]["tick"] - b["lead"]
                assert next_tick - now >= model.HORIZON
