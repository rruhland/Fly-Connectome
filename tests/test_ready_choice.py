from pathlib import Path
import json
import gzip

import numpy as np
import pytest


@pytest.fixture(scope="module")
def data():
    p = Path("artifacts/cl1949_ready_choice/results.json.gz")
    return json.loads(gzip.decompress(p.read_bytes()))


def test_preposition_and_closed_excursions(data):
    for rows in data["evidence"].values():
        assert len(rows)==48
        for row in rows:
            a = np.asarray(row["learned"]["issued"])
            b = np.asarray(row["negative"]["issued"])
            endpoint = np.array(row["ready"]["issued"][-1])
            assert a.shape==b.shape==(24,3)
            np.testing.assert_array_equal(a+b,np.tile(2*endpoint,(24,1)))
            np.testing.assert_array_equal(a[-1],endpoint)
            assert abs(a-endpoint).max()==6
            for pattern in row.values():
                err = np.array(pattern["error"])
                assert err.shape==(12,7)
                np.testing.assert_array_equal(pattern["chose"],err[:,4:].min(1)<err[:,:4].min(1))


def test_equal_first_and_counterfactuals(data):
    assert len(data["report"])==28
    for d in data["report"].values():
        for a,b,c,z in zip(d["learned"],d["first"],d["reverse"],d["stale"],strict=True):
            assert a["n"][::6]==b["n"][::6]
            assert a["n"][::6]==z["n"][::6]
            np.testing.assert_array_equal(1-np.array(a["choice"]),c["choice"])
            assert a["count"]==sum(a["slot"])==sum(a["n"])
            assert a["strong"]<=a["high"]<=a["count"] and a["strong"]<=a["floor"]
