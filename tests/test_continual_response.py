import numpy as np
import pytest

from scripts.continual.joint_response import Response
from scripts.continual import response_screen as screen


def test_online_fit_matches_offline_ridge():
    rng = np.random.default_rng(7)
    learner = Response()
    q = rng.normal(size=(60, 5))
    ref = rng.normal(size=q.shape)
    for i in range(1, len(q)-1):
        learner.observe(q[i-1], q[i], ref[i], q[i+1])
    for j in range(5):
        x = np.stack([np.diff(q[:-1, j]), ref[1:-1, j] - q[1:-1, j]], axis=1)
        y = np.diff(q[1:, j])
        h = x.T @ x + .05**2 * np.eye(2)
        expected = np.linalg.solve(h, x.T @ y + .05**2 * np.array([0., .5]))
        np.testing.assert_allclose(learner.weights[j], expected, atol=1e-10)
        np.testing.assert_allclose(learner.inverse[j], np.linalg.inv(h), atol=1e-10)


def test_contrast_cancels_initial_motion():
    rng = np.random.default_rng(87)
    learner = Response(weights=rng.uniform(0, .8, size=(5, 2)))
    targets = rng.normal(size=(6, 3, 5))
    a, b = rng.normal(size=(2, 5))
    positions = []
    for series in targets:
        prev, cur = a, b
        for target in series:
            delta, _ = learner.predict(prev, cur, target)
            prev, cur = cur, cur + delta
        positions.append(cur)
    np.testing.assert_allclose(learner.contrasts(targets), positions[1:] - positions[0], atol=1e-12)


def test_prefix_alignment_and_outcome_isolation():
    prior, ids, outcomes = screen.source()
    assert outcomes == {"wins": 25, "faults": 12}
    assert prior["wins"].count + prior["faults"].count == prior["carry"].count == 976
    cases = screen.cases()
    base = screen.table(prior, cases, range(14, 34), ids.copy())
    assert len(base) == len({r["launch"] for r in base}) == 19
    cases[14][1][1:, 3] += 1
    altered = screen.table(prior, cases, range(14, 34), ids.copy())
    assert base[0] != altered[0] and base[1:] == altered[1:]
    with pytest.raises(AssertionError):
        screen.table(prior, cases, [14], {base[0]["launch"]})


def test_archived_screen():
    result = screen.run()
    saved = screen.read(screen.OUTPUT / "results.json")
    for name, count in (("rapid", 19), ("deep", 43), ("wrist", 8)):
        panel = result[name]
        assert len(panel["rows"]) == count
        assert not panel["gate"]["passed"]
        for role, value in panel["early"].items():
            assert value == pytest.approx(saved[name]["early"][role])
        assert panel["first"]["carry"] == panel["first"]["frozen"]
    assert all(r["count"] == 60 for r in result["wrist"]["rows"])
