from pathlib import Path
import gzip
import json

import numpy as np
import pytest

from scripts.continual import startup_capacity as a


def test_knots_and_brake():
    u = np.arange(21.).reshape(7,3)
    x = np.zeros((24,35))
    z = a.requests(x,u[None])[0,:,2::11]
    np.testing.assert_allclose(z[:14:2],u)
    np.testing.assert_allclose(z[1:13:2],(u[1:]+u[:-1])/2)
    np.testing.assert_allclose(z[14:],0)
    with pytest.raises(ValueError):
        a.requests(x,u[:5][None])


def test_eligible():
    v = a.value(np.array([.05,.051,.051,.051]),np.array([.05,.045,.05,.06]),np.array([1,1,1,2]),2)
    assert v[0]<v[1]<v[2] and v[3]<v[0]


def test_common_movement_all_three_responses():
    f = Path("artifacts/cl1945_startup_capacity/results.json.gz")
    rows = json.loads(gzip.decompress(f.read_bytes()))["rows"]
    assert len(rows)==24 and sum(r["start"] is None for r in rows)==1
    for row in rows:
        if row["start"] is None:
            continue
        assert len(row["w"])==80
        assert np.shape(row["values"])==(3,3,83)
        for m in ("signed","delay","lead"):
            for law in (m,m+"_plain"):
                assert row[law]["shared"]["pitch"]==row["delay"]["shared"]["pitch"]
                assert row[law]["specific"]["pitch"]==row[m]["specific"]["pitch"]
                for v in row[law].values():
                    assert min(v["timing"])==v["floor"] and v["high"]==v["upper"][6]
                    assert np.max(abs(np.diff(v["pitch"],axis=0)))<=8
