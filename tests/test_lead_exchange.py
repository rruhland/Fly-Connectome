from hashlib import sha256
import gzip
import json
from pathlib import Path
import numpy as np

import pytest

from scripts.continual import lead_exchange as exp


def test_forecast_swap_and_saturated_prefix():
    target = np.tile([4., 6., 10., 12.], (3, 1)).T
    forecasts = {"a": np.ones_like(target)*3., "b": np.zeros_like(target)}
    i, paths = exp.exchange(np.zeros(3), target, [4]*4, forecasts, "a", "b")
    assert i == 1
    np.testing.assert_array_equal(paths[0][:2], paths[3][:2])
    np.testing.assert_array_equal(paths[1][:2], paths[2][:2])
    np.testing.assert_array_equal(paths[2][:, 0], [4., 6., 12., 15.])
    assert forecasts["a"].min() == 3 and forecasts["b"].max() == 0
    assert exp.exchange(np.zeros(3), target, [4]*4, forecasts, "a", "a")[0] is None


def test_swap_requires_both_counts():
    checks = exp.assess([[2, 1, 1, 2], [1, 2, 1, 1], [2, 2, 2, 2], [1, 2, 2, 1]])
    np.testing.assert_array_equal(checks[:, 3], [1, 0, 0, 1])
    np.testing.assert_array_equal(checks[:, 0], [1, -1, 0, -1])


def test_stresses_orthogonal():
    r = {"params": [2.]*142, "original": [7.]*27}
    p, rev, mix, both = exp.stresses(r)
    np.testing.assert_array_equal([p[106], rev[106], mix[106], both[106]], [2., -2., 2., -2.])
    assert (mix[31:58] == 3.).all() and (rev[31:58] == 2.).all()
    assert r["params"] == [2.]*142


def test_evidence():
    path = exp.ROOT/"results.json.gz"
    if not path.exists():
        pytest.skip("Evidence absent")
    data = json.loads(gzip.decompress(path.read_bytes()))
    for file, digest in data["pins"].items():
        assert sha256(Path(file).read_bytes()).hexdigest() == digest
    for panel, rows in data["rows"].items():
        for pair in exp.PAIRS:
            assert exp.summarize(rows, pair) == data["summary"][panel][pair]
            for row in rows:
                contrast = row["contrasts"][pair]
                for i, series in enumerate(contrast["nominal"]):
                    count = 0
                    for v, h, _, _ in series[1:]:
                        if v <= .05 or h < .045:
                            break
                        count += 1
                    assert count == contrast["hits"][0][i]
                if contrast["first"] is None:
                    assert all(a == b == c == d for a, b, c, d in contrast["hits"])
    for pair in exp.PAIRS:
        assert data["stable_two_way"][pair] == exp.criteria(data["summary"], pair)
