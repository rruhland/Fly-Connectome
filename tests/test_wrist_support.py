"""CL1428 optical diagnostic using only synthetic arrays and saved records."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import wrist_support as model, wrist_support_score as audit


def data():
    img = np.zeros((80, 80, 3), np.uint8)
    held = img.copy()
    held[40:47, 38:42] = 80
    pictures = np.stack([held]*11)
    stamps = [dict(ball=[40, 60, 8], stamp=i*.03) for i in range(11)]
    return img, pictures, stamps


def test_registration_and_disappearance():
    wall, pictures, stamps = data()
    pictures[-1] = np.roll(pictures[0], -10, axis=0)
    result = model.measure(wall, pictures, stamps, .31)
    assert model.retained(result, "first")
    assert not model.retained(result, "fixed")
    assert result["first"]["shift"] == (0, -10)
    pictures[-1] = wall
    assert not model.retained(model.measure(wall, pictures, stamps, .31), "first")
    assert not model.retained(model.measure(wall, pictures, stamps, None), "first")


def test_empty_relock_and_noise():
    wall, pictures, stamps = data()
    pictures[:2] = wall
    pictures[5:10] = wall
    result = model.measure(wall, pictures, stamps, .31)
    assert model.retained(result, "first")
    assert not model.retained(result, "refreshed")
    assert not model.retained(dict(first=dict(best=3, pixels=6)), "first")
    assert model.compare(wall, pictures[0], (40, 5, 10), wall) is None
    assert model.compare(wall, pictures[0], (40, 50, np.nan), wall) is None


def test_read_clock():
    wall, pictures, stamps = data()
    with pytest.raises(ValueError, match="Undelivered"):
        model.measure(wall, pictures, stamps, .3005)
    stamps[0]["stamp"] = .2
    with pytest.raises(ValueError, match="Noncausal"):
        model.measure(wall, pictures, stamps, .31)


def test_report():
    d = json.loads((audit.ROOT/"results.json").read_text())
    for p, digest in d["pins"].items():
        assert sha256(Path(p).read_bytes()).hexdigest() == digest
    for name, rows in d["panels"].items():
        for r in rows:
            for k in audit.METHODS[1:]:
                assert r["keep"][k] == model.retained(r["evidence"], k)
                assert not r["keep"][k] or r["at"] is not None
        for k in audit.METHODS:
            assert d["stats"][name][k] == audit.summarize(rows, k)
    baseline = d["stats"]["archive"]["base"]
    assert (baseline["positive"], baseline["timely"], baseline["false"]) == (18, 14, 19)
    assert len(d["paired"]) == 8


def test_identical_prefixes_and_partial_support():
    baseline = json.loads((audit.ROOT/"results.json").read_text())
    novel = baseline["panels"]["novel"]
    config = Path("artifacts/cl857_host_delivery/calibration.json")
    cost = json.loads(config.read_text())["cutoff_ms"]
    for pair in baseline["paired"]:
        rows = [r for r in novel if r["seed"] == pair["seed"]]
        assert audit.compare_pair(rows, cost) == pair
        assert pair["first"] >= pair["deadline"]
    partial = json.loads((audit.ROOT/"partial.json").read_text())
    for p, digest in partial["pins"].items():
        assert sha256(Path(p).read_bytes()).hexdigest() == digest
    hidden = {r["seed"]: r for panel in baseline["panels"].values() for r in panel
              if r["kind"] == "hidden" and r["at"] is not None}
    assert len(partial["rows"]) == len(hidden) == 4
    for r in partial["rows"]:
        old = hidden[r["seed"]]
        assert r["digests"][0] == old["digests"][0]
        assert r["digests"][1] != old["digests"][1]
        assert r["empty"] == old["empty"]
        assert r["at"] == old["at"]
        assert not model.retained(old["evidence"], "first")
        assert model.retained(r["evidence"], "first")
