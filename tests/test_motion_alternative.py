"""CL1494 numerical constraints, history fidelity and export separation."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.continual import motion_alternative as study
from scripts.continual import motion_alternative_public as views


def test_exact_per_tick_pitch_exchange_and_endpoint():
    base = np.zeros((4, 14, 5), int)
    inputs = np.tile([2, 6, 10, 8, 5, 3, 1, 0], (4, 1))
    u = study.project(base, base[0, 0], 3, 11, study.DIRECTIONS, inputs)
    np.testing.assert_array_equal(u[:, 5, 1:4], 10*study.DIRECTIONS)
    study.check(u[:1], base[0], base[0, 0], 3, 11, False)
    study.check(u[1:], base[0], base[0, 0], 3, 11, True)


def test_braking_and_opposed_absolute_bounds():
    base = np.zeros((2, 12, 5), int)
    base[:, :, 1] = 34
    base[:, :, 2] = -34
    directions = np.tile([1, -1, 0], (2, 1))
    requests = np.array([[20]*8, [-20]*8])
    u = study.project(base, base[0, 0], 2, 10, directions, requests)
    np.testing.assert_array_equal(u[0], base[0])
    assert u[1, 2, 1] == 26 and u[1, 2, 2] == -26
    study.check(u, base[0], base[0, 0], 2, 10, True)


def test_arm_response_at_first_read_and_static_hold():
    p = np.array(json.loads((study.history.ROOT/"cl1434.json").read_bytes())["rows"][0]["params"])
    u = np.tile(p[110:115], (40, 1))
    u[:, 1] += 2
    q = study.measured(p, u)
    np.testing.assert_allclose(q[1, 1]-q[0, 1], 2*study.STEP*.04*p[31])
    np.testing.assert_allclose(q[-1, 1]-q[0, 1], 2*study.STEP*p[39])
    np.testing.assert_allclose(q[15:], np.tile(q[15], (26, 1)))


def test_pins_summary_and_public_boundaries():
    data = json.loads((study.ROOT/"results.json").read_bytes())
    for path, digest in data["pins"].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest
    public, offsets = views.export()
    for key, view in (("public", public), ("offsets", offsets)):
        assert json.loads(gzip.decompress((study.ROOT/f"{key}.json.gz").read_bytes())) == view
    for panel, d in data["data"].items():
        assert study.summary(d["rows"]) == d["stats"]
        assert d["audit"]["branches"] == 96 and d["audit"]["worst"] < 1e-8
        for r in d["rows"]:
            seed = str(r["seed"])
            p, o = public[panel][seed], offsets[panel][seed]
            assert all(set(t) <= {"tick", "encoder", "obs", "issued", "cue"} for t in p)
            assert all("cue" not in t for t in p[:-1])
            assert r["error"] < 1e-8
            if r["cut"] is None:
                assert "cue" not in p[-1] and not o
                continue
            assert p[-1]["tick"] == r["cut"]-r["start"]
            assert np.all(np.ptp(o["common"], axis=1) == 0)
            assert np.all((np.array(o["exchange"])-o["first"]).sum(1) == 0)
            assert all(np.all(np.array(delta[-1]) == 0) for delta in o.values())
