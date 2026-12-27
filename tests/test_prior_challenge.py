"""CL1752. Check the one-dimensional regressions, film ownership and active traces."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import prior_challenge as study, prior_challenge_score as score
from scripts.continual import prior_challenge_active as active, prior_challenge_boundary as boundary


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


@pytest.fixture(scope="module")
def data():
    cache = {}
    results = []
    for name in ("results", "coupled", "boundary"):
        value = read(study.ROOT / f"{name}.json.gz")
        for f, digest in value["pins"].items():
            if f not in cache:
                cache[f] = sha256(Path(f).read_bytes()).hexdigest()
            assert cache[f] == digest, f
        results.append(value)
    return results


def test_uncertainty_geometry():
    h = np.array([0., .25, .5, .25, 0., 0., 0., 0.])
    for kind in ("gain", "delay"):
        p = study.uncertainty(h, kind)
        assert np.linalg.matrix_rank(p) == 1
        assert np.trace(p) == pytest.approx(32*study.primary.STEP**2)
        if kind == "delay":
            np.testing.assert_allclose(p @ h, 0., atol=1.e-12)
            np.testing.assert_allclose(p.sum(axis=0), 0., atol=1.e-12)
    assert np.trace(boundary.boundary()) == pytest.approx(np.trace(p))
    assert np.linalg.matrix_rank(boundary.boundary()) == 7
    with pytest.raises(ValueError):
        study.uncertainty(h, "extra")


def test_scalar_reconstruction(data):
    primary = data[0]
    for b in primary["blocks"]:
        x, y = study.primary.design(b["ready_u"], b["ready_q"])
        m = np.array(b["initial"][3])
        for role, d in [("delay", [-1, -2, 0, 2, 1, 0, 0, 0]),
                        ("gain", [0, 1, 2, 1, 0, 0, 0, 0])]:
            direction = np.array(d)*np.sqrt(32)*study.primary.STEP/np.linalg.norm(d)
            for j in range(3):
                axis = slice(8*j, 8*j+8)
                v = x[:, axis] @ direction
                expected = m[axis]+direction*(v@(y-x@m))/(1+v@v)
                actual = b["initial"][study.ROLES.index(role)][axis]
                np.testing.assert_allclose(expected, actual, rtol=0, atol=1.e-12)


def test_runs_and_omission(data):
    primary, _, extra = data
    assert len({b["seed"] for b in primary["blocks"]}) == 16
    assert len(primary["holds"]) == 4 and not any(h["active"] for h in primary["holds"])
    for b in primary["blocks"]:
        assert b["audit"]["frozen"]["changed"] == 0
        assert b["initial"][7] == b["initial"][1]
        assert b["initial"][8] == b["initial"][4]
    for owner in ("cold", "table", "old"):
        rows = primary["old"] if owner == "old" else [b[owner] for b in primary["blocks"]]
        summary = score.summarize(rows)
        assert primary["stats"][owner] == json.loads(json.dumps(summary, default=lambda x: x.tolist()))
        for r, v in zip(rows, extra["rows"][owner], strict=True):
            assert r["seed"] == v["seed"]
            assert not any(v["initial"][::8])
            for archive in (r, v):
                for phase, hit, minimum in (("phases", "hits", "floor"), ("high_phases", "high", "strong")):
                    assert archive[phase][6] == archive[hit]
                    assert np.min(archive[phase], axis=0).tolist() == archive[minimum]


def test_coupled_receipts_and_powers(data):
    primary, target, _ = data
    for result, (index, mode) in zip(target["proof"], active.CASES, strict=True):
        row, = read(active.path(index, mode))
        assert result["seed"] == row["seed"] == primary["blocks"][index]["seed"]
        assert result["proof"]["decisions"] == sum(bool(t["choice"]) for t in row["trace"])
        assert (result["proof"]["updates"] == 0) == (mode == "frozen")
        for u, key in zip(study.primary.ready(row), ("ready_u", "ready_q"), strict=True):
            np.testing.assert_array_equal(u, primary["blocks"][index][key])
        expiry = next(t["i"] for t in row["trace"] if t["stopped"])/30
        for j, threshold in enumerate((.045, .050)):
            n = 0
            for h in row["contacts"][1:]:
                if h["speed"] <= .05 or h["rise"] < threshold or h["time"] >= expiry:
                    break
                n += 1
            assert result["grades"][6][j] == n
        if index == 12:
            assert result["grades"] == [[2, 2]]*13
