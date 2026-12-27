"""CL1758. Check public inputs, matched actions and the early update decomposition."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import shape_trial_report as report
from scripts.continual.ready_credit import design, ready, STEP


@pytest.fixture(scope="module")
def archives():
    data = report.read("results.json.gz")
    update = report.read("prefix.json.gz")
    summary = json.loads((report.ROOT/"summary.json").read_bytes())
    cache = {}
    for archive in (data, update, summary):
        for path, digest in archive["pins"].items():
            if path not in cache:
                cache[path] = sha256(Path(path).read_bytes()).hexdigest()
            assert cache[path] == digest, path
    summary.pop("pins")
    assert summary == report.summarize(data, update)
    return data, update, summary


def test_equal_uncertainty_independent_solution(archives):
    # Recover the three initial estimates by normal equations in coefficient space.
    prior = Path("artifacts/cl952_body_recheck/priors.json")
    trained = np.array(json.loads(prior.read_bytes())["broad"]["P"])
    mean = np.tile([0., .25, .5, .25, 0., 0., 0., 0.], 3)
    for row in archives[0]["attempts"]:
        sample, = report.read(f'cold-{row["index"]}.json.gz')
        x, y = design(*ready(sample))
        assert row["initial"]["shape"] == row["initial"]["frozen"]
        for name in ("shape", "cold", "boundary"):
            covariance = np.zeros((24, 24))
            for j in (0, 8, 16):
                block = slice(j, j+8)
                p = trained[block, block] if name == "shape" else np.eye(8)
                if name == "boundary":
                    p[0, 0] = 0.
                covariance[block, block] = p*(32*STEP**2 / np.trace(p))
            idx = np.flatnonzero(covariance.diagonal())
            a = x[:, idx]
            solve = np.linalg.inv(covariance[np.ix_(idx, idx)])+a.T@a
            expected = mean.copy()
            expected[idx] += np.linalg.solve(solve, a.T@(y-x@mean))
            np.testing.assert_allclose(expected, row["initial"][name], atol=1.e-11, rtol=0)


def test_first_starts_and_receipts(archives):
    data = archives[0]
    assert data["names"] == ["cold", "shape", "boundary", "frozen", "prior", "table"]
    assert len(set(tuple(r["actual"]["cold"]["film"]["params"][31:58])
                   for r in data["attempts"])) == 12
    for record in data["attempts"]:
        i = record["index"]
        cold, = report.read(f"cold-{i}.json.gz")
        for actor in data["names"]:
            row, = report.read(f"{actor}-{i}.json.gz")
            assert row["seed"] == 175801+i and row["offer"] == 0 and row["cue"]["support"] == 0
            assert row["prefix"] == cold["prefix"] and row["idle"] == cold["idle"]
            trace = row["trace"]
            result = record["actual"][actor]
            assert record["proof"][actor]["decisions"] == sum(bool(t["choice"]) for t in trace)
            assert (record["proof"][actor]["updates"] == 0) == (actor == "frozen")
            tape = np.array([t["issued"] for t in trace[16:]])/STEP
            np.testing.assert_array_equal(tape, result["film"]["tape"])
            if actor == "cold":
                np.testing.assert_array_equal(record["fixed_images"][actor]["pitch"], tape[:, 1:4])
            expiry = next((t["i"] for t in trace if t["stopped"]), 60)/30
            for mm, phases in zip((45, 50), result["phases"], strict=True):
                n = 0
                for c in row["contacts"][1:]:
                    if c["speed"] <= .05 or c["rise"] < mm/1000 or c["time"] >= expiry:
                        break
                    n += 1
                assert n == phases[6]
    for i in (12, 13):
        row, = report.read(f"shape-{i}.json.gz")
        assert row["level"] is None and row["seed"] == 175801+i
        assert not any(t["started"] for t in row["trace"])


def test_score_and_prediction_comparisons(archives):
    data, _, summary = archives
    for actor, result in summary["actors"].items():
        assert not any(result["fixed_mismatches"].values())
        assert result["total"]["hits"] == result["total"]["high"]
        for metric in ("hits", "high"):
            pair = result["vs_shape"][metric]
            assert not pair["opening_gains"]
            assert pair["changed"] == ([175806] if actor == "frozen" else [])
        differences = np.array([np.mean(r["forecast"][actor])-np.mean(r["forecast"]["shape"])
                                for r in data["attempts"]])
        worst = min(np.delete(differences, i).mean() for i in range(12))
        assert result["forecast"]["omit_best"] == pytest.approx(worst)
        assert result["forecast"]["intervals"] == 60
    assert summary["actors"]["cold"]["forecast"]["shape_reduction"] > .10
    assert summary["actors"]["boundary"]["forecast"]["omit_best"] < 0


def test_two_receipts_are_sufficient(archives):
    # Batch-fit only the first two increments on each history and predict the next five.
    for base, record in zip(archives[0]["attempts"], archives[1]["records"], strict=True):
        for actor in ("shape", "frozen"):
            side = record[actor]
            bank = side["proposals"]
            assert bank["projected"]["step"] == bank["updated"]["step"]
            assert bank["remainder"]["step"] == bank["frozen"]["step"]
            initial = np.array(base["initial"][actor]).reshape(3, 8)
            for j in range(3):
                du = np.array(side["issued"])[:, j]
                dy = np.array(side["measured"])[:, j]
                x = np.array([[du[k-d] if d <= k else 0. for d in range(8)] for k in range(7)])
                a = x[:2]
                matrix = a.T@a + np.eye(8)/(4*STEP**2)
                update = np.linalg.solve(matrix, a.T@(dy[:2]-a@initial[j]))
                body = initial[j]+update
                np.testing.assert_allclose(x[2:]@body, np.array(bank["updated"]["prediction"])[:, j],
                                           rtol=0, atol=1.e-10)
                assert sum(body[:3]) == pytest.approx(bank["projected"]["body"][j])
            if record["seed"] == 175806:
                assert bank["updated"]["step"] == [8, 7, 8]
                assert bank["frozen"]["step"] == [7, 4, 7]
                for key in ("increment", "displacement"):
                    assert sum(bank["updated"][key]) < sum(bank["frozen"][key])
