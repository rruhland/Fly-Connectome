import json
from xml.etree import ElementTree

import numpy as np
import pytest

from scripts.continual import contact_rethink as model
from scripts.continual import contact_rethink_direct as direct
from scripts.continual import contact_rethink_search as search
from scripts.continual import contact_rethink_side as side
from scripts.continual import contact_rethink_score as score


def test_rotating_support_derivative():
    n = model.unit(np.array([[.2, 1., .55]]))
    face = model.unit(np.array([[.1, .02, 1.]]))
    p = model.support(n, face)
    np.testing.assert_allclose(model.support(n, -face), p)
    np.testing.assert_allclose(model.dot(p, face), .006)
    np.testing.assert_allclose(np.linalg.norm(p-.006*face), .076)
    spin = np.array([1., -2., 3.])
    center = np.array([.32, .85, -.44])
    twist = np.cross(spin, face)
    pose = np.column_stack((np.zeros((1, 3)), face))
    ahead = pose+np.column_stack((center[None], twist))/6000.
    args = (pose, ahead, p+.02*n, np.zeros((1, 3)), 5*n)
    e, v, _, speed, _ = model.impact("rim", *args)
    np.testing.assert_allclose(e[0, :3], 0., atol=1.e-13)
    np.testing.assert_allclose(v, n)
    np.testing.assert_allclose(speed, model.dot(n, center+np.cross(spin, p)))
    with pytest.raises(ValueError):
        model.impact("wrong", *args)


def test_wall_has_zero_normal_rotational_velocity():
    axis = np.array([[1., 0., 0.]])
    n = model.unit(np.array([[0., .85, .43]]))
    e, _, _, speed, _ = side.wall(axis, 2*n, .096*n, np.zeros_like(n), 1.89*2*n, .096, .004, .37)
    np.testing.assert_allclose(e, 0., atol=1.e-13)
    np.testing.assert_allclose(speed, 2.)


def test_smooth_pulse_leaves_every_pre_cue_rate_intact():
    base = np.random.default_rng(9).uniform(-.8, .8, (72, 5))
    limits = np.array([[.08]*5])
    x = search.tapes(base, search.AXES*2., 7, 25., limits)
    np.testing.assert_array_equal(x[0], base)
    assert (x[:, :7] == base[:7]).all()
    assert (x[:, 40:] == base[40:]).all()
    assert np.max(abs(x)) <= .8


def test_no_approach_is_no_evidence():
    x = search.AXES
    err = np.full((len(x), 6), np.nan)
    hit = np.zeros(len(x), bool)
    v = np.zeros((len(x), 3))
    center, cost = search.choose(x, err, hit, hit, v, v, .7)
    np.testing.assert_array_equal(center, x[0])
    assert (cost == 1.e5).all()


def test_perturbations_reflect_only_pan_and_roll():
    f = np.array([.2, 1.24, .6, -.03, -3., .13])
    mirrored = f*np.array([-1, 1, 1, -1, 1, 1])
    np.testing.assert_array_equal(direct.features(f), direct.features(mirrored))
    assert direct.eligible(f, .08)
    assert not direct.eligible(f, .055)
    assert not direct.eligible([0., 1.2], .1)
    base = np.zeros((72, 5))
    u, v = [direct.commands(base, 7, q, 29., np.full((1, 5), .08), np.arange(97))
            for q in (f, mirrored)]
    np.testing.assert_array_equal(u, v*[-1., 1., 1., 1., -1.])
    np.testing.assert_array_equal(u[1:49], -u[49:])
    np.testing.assert_array_equal(u[0], base)


def test_counterfactual_reward_pairs():
    rows = []
    for lateral, winner in ((.1, 1), (.4, 2)):
        reward = np.zeros((3, 97))
        reward[:, winner] = 1.
        rows.append(dict(f=[lateral, 1.25, .5, 0., -3., .1], wins=reward))
    data = direct.train(rows)
    f = rows[0]["f"]
    assert direct.choose(data, f, "paired") == 1
    assert direct.choose(data, f, "rolled") == 2
    assert direct.choose(data, f, "early") == 0
    assert direct.choose(data, f, "constant") == direct.choose(data, rows[1]["f"], "constant")
    rows[0]["wins"][:] = 1.
    assert direct.choose(direct.train(rows[:1]), f, "paired") == 0
    with pytest.raises(ValueError):
        direct.choose(data, f, "illegal")


def test_no_rounds_replaced_and_grid_counts_match():
    archives = [score.source.read(p) for p in (model.OUT, search.OUT, side.OUT)]
    pilot, trained, wall = archives
    assert all(score.source.digest(k) == v for d in archives for k, v in d["pins"].items())
    examples = {r["k"]: r for r in pilot["rows"]}
    report = score.teaching(examples, trained, wall, pilot["limits"])
    assert all(x["trials"] == x["unique"] == 15*8*21 for x in report["stats"].values())
    assert [sum(r["wins"]) for r in report["grids"]] == [2, 2, 5, 14]
    assert max(r["max_ms"] for r in report["grids"]) < 3.
    assert all(19. < r["span_mm"] < 25. for r in report["grids"])
    ElementTree.fromstring(score.figure(report["grids"]))


def test_recompute_selection_on_other_panel():
    raw = score.source.read(direct.OUT)
    pilot = {r["k"]: r for r in score.source.read(model.OUT)["rows"]}
    assert all(score.source.digest(k) == v for k, v in raw["pins"].items())
    survey = score.source.read(score.source.TEST)["rows"]
    report = score.actions(survey, pilot, raw)
    saved = json.loads(score.OUT.read_text())
    assert json.loads(json.dumps(report)) == saved["direct"]
    assert report["all"]["early"]["legal"]["total"] == 183
    assert report["all"]["early"]["stable"]["total"] == 168
    assert all(score.source.digest(k) == v for k, v in saved["pins"].items())


def test_no_nominal_high_rescue_hidden_under_the_averages():
    from scripts.continual import contact_rethink_breakdown as breakdown
    result = breakdown.report()
    saved = json.loads(breakdown.OUTPUT.read_text())
    assert all(saved[k] == v for k, v in result.items())
    assert all(score.source.digest(k) == v for k, v in saved["pins"].items())
    assert result["failures"]["legal"] == [0, 592, 439]
    assert result["failures"]["new_contact"] == 4
    assert all(g["touched"] == 41 for g in result["contacts"])
