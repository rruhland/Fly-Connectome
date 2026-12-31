"""Public-only motor invariants and independent CL2055 evidence checks."""
import gzip
import json

import numpy as np
import pytest

from scripts.continual import rival_restore55 as body
from scripts.continual import rival_restore55_live as live
from scripts.continual import rival_restore55_trial as trial
from scripts.continual import rival_restore55_score as score
from scripts.continual import rival_restore55_natural as physical
from scripts.continual import rival_restore55_report as report

LIM = np.repeat(np.array([[.1], [-1.], [1.]]), 5, axis=1)


def fake(steps=90):
    rng = np.random.default_rng(2055)
    data = rng.normal(size=(steps, 15))
    memory = body.Memory()
    memory.update((data, data.reshape(steps, 3, 5).transpose(0, 2, 1)@np.array([.3, .55, .18])))
    return memory


def read(path):
    b = path.read_bytes()
    return json.loads(gzip.decompress(b) if path.suffix == ".gz" else b)


def test_public_orientation_and_response():
    q = np.arange(35).reshape(7, 5)/500
    ref = q*.6+.2
    d = body.observations(q, ref, LIM[0])
    np.testing.assert_allclose(d[0][:, :5], (ref[1:-1]-q[1:-1])/.1)
    np.testing.assert_allclose(d[0][:, 5:10], np.diff(q, axis=0)[:-1]/.1)
    np.testing.assert_allclose(d[0][:, 10:], np.diff(ref, axis=0)[1:]/.1)
    np.testing.assert_allclose(d[1], np.diff(q, axis=0)[1:]/.1)
    x, y = body.difference(d, (d[0][:2], d[1][:2]))
    assert x.shape == (2, 15) and y.shape == (2, 5)
    assert not x.any() and not y.any()
    with pytest.raises(ValueError):
        body.observations(q, ref[:2], LIM[0])


def test_dynamics_sign_and_feedback_stability():
    model = fake().read()
    a, b = body.plant(model.weights)
    rng = np.random.default_rng(998)
    s = rng.normal(size=20)
    u = rng.normal(size=5)
    q, v, ref, last = np.split(s, 4)
    moved = model.weights@np.concatenate([ref-q, v, -u])
    np.testing.assert_allclose(a@s+b@u, np.concatenate([q+moved, moved, ref-u, u]))
    assert max(abs(np.linalg.eigvals(a+b@model.gain))) < 1.


def test_statistics_are_private_until_update():
    with pytest.raises(ValueError):
        body.Memory().read()
    base = fake()
    before = base.read()
    learner = body.Memory(base)
    learner.update((np.ones((2, 15)), np.ones((2, 5))))
    assert base.count == before.count == 90 and learner.count == 92
    np.testing.assert_array_equal(base.read().gain, before.gain)
    assert not np.allclose(before.gain, learner.read().gain)


def test_no_goal_or_encoder_for_blind_and_gap_propagation():
    model = fake().read()
    zero = np.zeros(5)
    echo = body.Feedback(model, LIM, zero, "rates")
    pale = body.Feedback(model, LIM, zero, "blind")
    movement = np.ones(5)*.2
    for item in (echo, pale):
        np.testing.assert_array_equal(item.step(None, zero, zero, applied=movement), movement)
        item.step(None, movement*LIM[0], zero)
        np.testing.assert_allclose(item.state[10:15], -movement)
    np.testing.assert_allclose(echo.state[:5], model.weights[:, 10:]@-movement)
    assert not pale.state[:10].any()
    with pytest.raises(ValueError):
        body.Feedback(model, LIM, zero, "frozen").step(zero, zero, zero)


def test_impulses_and_stream_causality():
    models = {k: fake().read() for k in ("paired", "direct", "prior")}
    err = trial.impulses("earlier", [3, 0, 2])
    assert err.shape == (2, 6, 5)
    np.testing.assert_allclose(err[1].sum(0), 0., atol=1.e-12)
    assert np.abs(err[0]).max() == .12
    for role in live.ROLES[1:]:
        pair = [live.Restore(role, models, LIM, np.zeros(5), np.ones(5)) for _ in range(2)]
        for k in range(6):
            u = err[0, k]
            a = np.ones(5)*.99
            c = pair[0].command(a, a, u)
            np.testing.assert_array_equal(c, pair[1].command(a, a, u))
            assert max(abs(c)) <= .8
            assert np.all(np.abs(pair[0].drive.target) <= 1.)
        assert pair[0].drive is not pair[1].drive


def test_stream_never_reads_a_future_observation():
    class Guard:
        tick = 0
        def __len__(self):
            return 46
        def __getitem__(self, k):
            assert self.tick == k
            return np.zeros(5)
    for role in body.ROLES:
        q = Guard()
        stream = trial.Stream(body.Feedback(fake().read(), LIM, np.zeros(5), role),
                              q, q, 24, np.zeros((6, 5)))
        for i in range(47):
            q.tick = i
            np.testing.assert_array_equal(stream(i, np.zeros(5), np.zeros(5)), np.zeros(5))


def test_archived_practice_scores_and_independent_counts():
    with np.load(trial.source.TRAIN) as z:
        expected = int((z["length"]-2).sum())*10
        keys = set(map(tuple, z["key"]))
        assert len(keys) == 48
        assert list(np.unique(z["family"], return_counts=True)[1]) == [16, 16, 16]
        assert np.abs(z["issued"]).max() <= .8
    frozen = read(score.REPORT)
    for model in frozen["acquisition"]["fits"].values():
        assert model["count"] == expected
        assert model["radius"] < 1.
        np.testing.assert_allclose(body.acquire(model["weights"]), model["gain"])
    for panel, path in (("earlier", trial.PILOT), ("next", trial.NEXT)):
        data = read(path)
        if panel == "earlier":
            assert not keys & {tuple(x["index"]) for x in data["rows"]}
        heights = 3 if panel == "next" else 1
        assert data["checks"] == len(data["rows"])*heights*len(trial.ROLES)
        result = score.analyze(data["rows"])
        for k in result:
            assert result[k] == frozen[panel][k]
        offset = {}
        previous = -1
        for r in data["rows"]:
            k = r["meeting"]-12
            source = r["results"]
            for error in trial.ERRORS:
                if previous != r["index"][0]:
                    offset[error, "reset"] = expected
                for name in body.ROLES:
                    actual = source[f"{error}_{name}"]
                    diff = np.subtract(actual["tape"], source[f"{error}_open"]["tape"])
                    np.testing.assert_array_equal(diff[:k], 0.)
                    if name in ("carry", "reset"):
                        assert actual["count"] == offset.get((error, name), expected)
                        offset[error, name] = actual["count"]+actual["added"]
                    else:
                        assert actual["count"] == expected
            previous = r["index"][0]


def test_chronological_ordinary_counts_and_pins():
    frozen = read(score.REPORT)
    delivered = trial.checked(report.REPORT, set())
    n = frozen["acquisition"]["fits"]["direct"]["count"]
    with np.load(trial.source.TRAIN) as z:
        seen = set(map(tuple, z["key"]))
    for k, path in physical.PATHS.items():
        data = read(path)
        result = report.natural(data, seen if k == "earlier" else set())
        for field in result:
            assert delivered[k][field] == result[field]
        assert result["counts"]["opening"] == (25 if k == "earlier" else 24)
        assert {r["index"][0] for r in data["rows"] if r["branch"] == "opening"} == set(range(24))
        assert data["checks"] == 3*(result["counts"]["opening"]+result["counts"]["active"]*len(live.ROLES))
        previous = -1
        clock = dict.fromkeys(physical.PEOPLE, n)
        for r in data["rows"]:
            if r["branch"] == "opening":
                assert list(r["results"]) == ["stock"]
            if len(r.get("results", {})) <= 1:
                continue
            if previous != r["index"][0]:
                clock["reset"] = n
            for name in physical.PEOPLE:
                m = r["results"][name]
                assert m["before"] == clock[name]
                clock[name] += m["added"]
            previous = r["index"][0]


def test_empty_wait_pending_and_late_bypass():
    from scripts.continual import rival_restore55_return as rule
    z = np.zeros(5)
    for branch in ("opening", None, "wait", "high_front", "low", "wide"):
        assert rule.begin(branch, None, LIM, z) is None
    assert rule.begin("rejoin", 2, LIM, z) is None
    for branch in ("rejoin", "high_rejoin"):
        tap = rule.begin(branch, None, LIM, z)
        gap = np.array([.1, .9, -.1, -.9, 0.])
        np.testing.assert_allclose(tap.step(z, gap, z), [-.2, -.4, .2, .4, 0.])
        for k in range(45):
            tap.step(z, z, z)
        np.testing.assert_array_equal(tap.step(z, z, gap), gap)


def test_exploratory_comparison():
    from scripts.continual import rival_restore55_clearance as audit
    record = trial.checked(audit.REPORT, set())
    for panel in audit.PANELS:
        data = read(audit.ROOT/f"compare-{panel}.json.gz")
        result = audit.score(data)
        for k in result:
            assert record[panel][k] == result[k]
        assert result["wait_gap"] < 1.e-8
        if panel != "carry":
            assert record[panel]["wait_rate"] < 1.e-8
            assert data["checks"] == 0
        else:
            assert data["checks"] == 6*len(data["rows"])
