from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import reference_lead as lead, reference_lead_score as score


def test_next_command_and_boundary():
    memory = lead.Memory()
    a = lead.Movement(memory, np.zeros(3))
    first = np.array([2., -2., 4.])
    np.testing.assert_array_equal(a.receive(first), first*.5)
    a.receive(first + 1)
    assert memory.used == 6
    np.testing.assert_array_equal(memory.y[:6], [1]*3 + [-1]*3)
    b = lead.Movement(memory, np.zeros(3), learn=False)
    c = lead.Movement(memory, np.zeros(3), learn=False)
    np.testing.assert_allclose(b.receive(first), -c.receive(-first))
    assert memory.used == 6


def test_nearest_includes_all_ties_and_label_control():
    memory = lead.Memory()
    key = np.ones((3, 7))
    for i in range(90):
        memory.learn(key, np.full(3, 1+i/90))
    old = memory.y[:memory.used:2].copy()
    assert memory.used == 540
    expected = (270 * (1 + 44.5/90) + .125)/270.25
    np.testing.assert_allclose(memory.forecast(key), expected)
    flipped = deepcopy(memory)
    flipped.reverse()
    np.testing.assert_allclose(flipped.forecast(key), -expected + .25/270.25)
    np.testing.assert_array_equal(memory.y[:memory.used:2], old)


def test_shared_prefix_and_expiry_queue():
    a = np.zeros((20, 5))
    a[2:6, 1:4] = np.array([4, 8, 12, 16])[:, None]
    b = a.copy()
    b[4:6, 1:4] = 8
    def run(u):
        return score.play(score.banks(lead.Memory()), "carry", u, 2, 6, [4]*4)
    v, left = run(a)
    w, right = run(b)
    np.testing.assert_array_equal(v[:5], w[:5])
    assert left["commands"][:2] == right["commands"][:2]
    np.testing.assert_array_equal(v[3:6, 1:4], left["commands"][:-1])
    assert (v[6:] == v[5]).all()
    assert v[2, 1] == 0 and v[3, 1] == 4
    assert left["prediction"]["n"] == 3


def test_pitch_origin_and_absent_labels():
    with pytest.raises(ValueError):
        lead.Movement(lead.Memory(), np.full(3, np.nan))
    u = np.full((18, 5), 30.)
    u[1:, 1:4] = 34
    v, trace = score.play(score.banks(lead.Memory()), "rate", u, 1, 4, [4]*3)
    assert v.max() == 34
    assert trace["commands"][0] == [34]*3
    x = score.scored_predictions(np.array([[1., 2., 0.], [-1., 3., 0.]]), np.zeros(3),
                                 [[-2, -1, 0], [100, 100, 100]])
    assert x["reverse"] == x["caught"] == x["false"] == 1
    assert x["mae"] == pytest.approx(2/3)


def test_evidence():
    path = score.ROOT/"results.json.gz"
    if not path.exists():
        pytest.skip("Pilot evidence has not been generated")
    report = json.loads(gzip.decompress(path.read_bytes()))
    for file, digest in report["pins"].items():
        data = score.logs.recorded().encode() if file == score.logs.SOURCE else Path(file).read_bytes()
        assert sha256(data).hexdigest() == digest
    rows = report["rows"]
    assert (len(rows["bounce"]), len(rows["table"]), len(rows["desk"])) == (24, 96, 18)
    for episode in rows["bounce"]:
        for role, action in episode["roles"].items():
            hits = 0
            for c in action["contacts"][1:]:
                if c[0] <= .05 or c[1] < .045:
                    break
                hits += 1
            assert hits == action["hits"]
            if role == "timely":
                assert action["commands"] == episode["roles"]["direct"]["commands"]
    for episode in rows["table"]:
        for role, action in episode["roles"].items():
            assert action["error"] == abs(action["speed"] - episode["target"])
    for k in ("bounce", "table"):
        assert score.summarize(rows[k], k) == report["summary"][k]
    assert score.summarize(rows["desk"][-8:], "desk") == report["summary"]["desk"]["later"]
    assert report["advance"] == all(report["checks"].values())
