"""CL2002. Simulated calibration, public receipt discipline and scoring parity."""
import numpy as np
import pytest

from scripts.continual import small_excursion_panel as panel
from scripts.continual import small_excursion_trial as trial
from scripts.continual import small_excursion_setup as setup
from scripts.continual import small_excursion_motor as motor

fit = trial.fit
c = setup.c


def pilot():
    return panel.generate("pilot")


def test_protocol_selection():
    with np.load(fit.learn.SCREEN) as x:
        score = x["metric"].mean(axis=1)
        gain = score[:, 1, 0]-score[:, 0, 0]
        choices = np.flatnonzero((gain>=.85*gain.max()) & (gain>.10*score[:, 1, 0]))
        costs = x["cost"].mean(axis=1)
        index = min(choices, key=lambda i: (abs(x["moves"][i]).sum(), costs[i, 0], costs[i, 2]))
        assert index==x["chosen"]
        assert fit.work.selected()==(-3, 3, 0)


def test_calibration_bounds_and_absent_ball():
    _, p, _ = pilot()
    world, u, values = setup.prepare(p, fit.work.selected(), dense=True)
    assert u.shape==(len(p), 24, 5)
    assert not u[:, 3:].any() and not u[:, :, [0, 4]].any()
    assert abs(np.diff(u, axis=1, prepend=0.)).max()==3
    assert abs(np.diff(u, n=2, axis=1, prepend=0.)).max()==3
    assert not values[..., [c.LIVE, c.NUMBER, c.CLOSING]].any()
    assert (world.start[:, c.LIVE]==1).all() and not world.start[:, c.TIME].any()
    for block in (c.Q, c.FACE, c.NORMAL):
        np.testing.assert_array_equal(values[:, -1, -1, block], world.start[:, block])
    np.testing.assert_array_equal(world.start[:, c.BALL], p[:, 115:118])
    np.testing.assert_array_equal(world.start[:, c.VELOCITY], p[:, 118:121])
    with pytest.raises(ValueError):
        setup.prefix((0, 5, 0))


def test_lag_control_and_branch_isolation():
    _, p, errors = pilot()
    world, _, _ = trial.calibrations(p, errors)
    ordinary = c.Court(p)
    lag = c.Court(trial.changed_response(p))
    start = world._data.copy()
    target = fit.learn.evaluation(world)
    np.testing.assert_array_equal(world._data, start)
    np.testing.assert_allclose(target, fit.learn.evaluation(lag), rtol=0., atol=1.e-10)
    raw = fit.learn.evaluation(ordinary)
    np.testing.assert_allclose(target[..., 2], raw[..., 2], rtol=0., atol=1.e-10)
    assert np.max(abs(target-raw))>1.


def test_only_public_completed_receipts():
    _, p, errors = pilot()
    _, observed, u = trial.calibrations(p, errors)
    model = fit.policy()
    w = model.calibrate(observed, u)
    np.testing.assert_allclose(w, model.calibrate(observed+8., u))
    absent = model.calibrate(np.zeros_like(observed), u)
    np.testing.assert_array_equal(absent, np.broadcast_to(model.default, w.shape))
    with pytest.raises(ValueError):
        model.calibrate(observed[:, :-1], u)
    bad = u.copy()
    bad[0, 1, 0] = 0.
    with pytest.raises(ValueError):
        model.calibrate(observed, bad)
    with pytest.raises(ValueError):
        motor.early(np.zeros((1, 5, 3)), np.zeros((1, 5, 3)))


def test_unchanged_prior_play():
    import cv2
    cv2.setNumThreads(1)
    _, params, _ = pilot()
    p = params[1]
    live = trial.live
    seed = 20020501
    empty = live.render.empty(p, seed, seed, False)
    agent = live.prior.player("curve")
    prior = live.trial(agent.weights(), fit.work.steering(), agent.estimate().values(),
                       "all", empty, 0., p, seed, seed, False, "paired")
    baseline = trial.run(c.Court(p), p[:5], seed, False, empty, agent.weights())
    for key in ("command", "hits", "power", "strict", "measured", "issued", "coast"):
        assert baseline[key]==prior[key]


def test_online_and_frozen_have_same_first_six_commands():
    import cv2
    cv2.setNumThreads(1)
    _, params, _ = pilot()
    p = params[1]
    seed = 20020501
    empty = trial.live.render.empty(p, seed, seed, False)
    model = fit.policy()
    a, b = [trial.run(c.Court(p), p[:5], seed, False, empty, model.default, updating=w)
            for w in (None, model)]
    stop = a["start"]+motor.EARLY
    assert a["command"][:stop]==b["command"][:stop]
    assert not a["updated"] and b["updated"]


def test_training_trajectories_outside_deployment():
    import ast
    import inspect
    for m in (motor, motor.public, trial.public):
        tree = ast.parse(inspect.getsource(m))
        deps = [n.name for statement in ast.walk(tree) if isinstance(statement, (ast.ImportFrom, ast.Import))
                for n in statement.names]
        assert not set(deps).intersection({"small_excursion_setup", "small_excursion_practice",
                                           "field_court", "small_excursion_screen", "small_excursion_fit"})


def test_frozen_panel_and_move_control():
    import hashlib
    assert panel.pins()==panel.LOCK.read_text()
    rosters = panel.load(panel.ROOT/"roster.json.gz")
    data = panel.load(panel.ROOT/"first.json.gz")
    assert data["lock"]==hashlib.sha256(panel.LOCK.read_bytes()).hexdigest()
    assert panel.encode(rosters["first"])==panel.encode(panel.enroll("first"))
    groups = rosters["first"]["groups"]
    assert len(groups)==200 and np.isin(groups, panel.FITTED).sum()==140
    rows = data["rows"]
    for mode in panel.MODES:
        assert len(rows[mode])==len(groups)
        for r in rows[mode]:
            trial.live.replay.verify(r)
    for frozen, updating in (("fixed", "during"), ("blind", "during_move")):
        for a, b in zip(rows[frozen], rows[updating], strict=True):
            first = a["start"]+motor.EARLY
            assert a["command"][:first]==b["command"][:first]
            assert b["updated"]==(a["end"]>first)


def test_treatment_inputs_and_shared_settings():
    rosters = panel.load(panel.ROOT/"roster.json.gz")
    base = rosters["first"]
    for name in ("bias", "coarse", "payload", "images"):
        record = rosters[name]
        size = len(record["groups"])
        for key in ("groups", "camera", "shifted"):
            assert record[key]==base[key][:size]
        if name!="payload":
            assert record["params"]==base["params"][:size]
        if name!="coarse":
            assert record["errors"]==base["errors"][:size]
    assert rosters["payload"]["params"]!=base["params"][:60]
    assert rosters["coarse"]["errors"]!=base["errors"][:60]


def test_archived_scores():
    from scripts.continual import small_excursion_report as report
    source = panel.load(panel.ROOT/"report.json.gz")
    for name, result in source["panels"].items():
        archive = panel.load(panel.ROOT/f"{name}.json.gz")
        for mode, rows in archive["rows"].items():
            summary = result["groups"]["all"]["scores"][mode]
            assert summary["powers"]==sum(r["power"] for r in rows)
            assert summary["total50"]==sum(r["strict"] for r in rows)
            assert sum(summary["distribution"])==len(rows)
            assert summary["runs"]==[sum(r["power"]>=k for r in rows) for k in report.LEVELS]
            assert summary["strict"]==[sum(r["strict"]>=k for r in rows) for k in report.LEVELS]
