import json
from pathlib import Path
import gzip
import numpy as np
import pytest
from scripts.continual import inertial_rate as actor


def read(name):
    path = Path("artifacts/cl1918_inertial_rate")/(name+".json.gz")
    return json.loads(gzip.decompress(path.read_bytes()))


def test_public_activation():
    rng = np.random.default_rng(1918)
    w = rng.normal(size=(3,actor.SIZE))
    x = rng.normal(size=(18,35))
    y = actor.control(x,8.,w)
    np.testing.assert_array_equal(y[:,:,:2],np.repeat(x[None,:,:2],3,axis=0))
    x[:,2:] = -300
    np.testing.assert_allclose(y[:,:6],actor.control(x[:6],8.,w))
    with pytest.raises(ValueError):
        actor.control(x,np.nan,w)


def test_recurrence():
    w = np.zeros((1,actor.SIZE))
    w[0,-3:] = [.3,.6,-.3]
    x = actor.control(np.ones((11,35)),7.,w)
    a = x[0,:,2:].reshape(11,3,11)
    for u,v in ((12,-3),(-20,7)):
        result = a[:,:,2]*u/24+a[:,:,3]*v/8+.32*v-.10*u
        np.testing.assert_allclose(result,.3*v)
    np.testing.assert_array_equal(a[:,:,5],.6)
    np.testing.assert_array_equal(a[:,:,6],-.3)


def test_choice():
    data = read("fit")
    assert np.argmax(data["values"][0])==data["index"]
    assert data["w"]==data["pool"][data["index"]]
    assert not any("cl1916" in p for p in data["pins"])


def test_scores():
    data = read("results")
    for panel,rows in data["rows"].items():
        assert len(rows)==dict(practice=32,later=16,transfer=48)[panel]
        for k,r in data["report"][panel].items():
            assert sum(t[k]["n"] for t in rows)==r["n"]
            assert sum(min(t[k]["upper"]) for t in rows)==r["strong"]
            for t in rows:
                a = t[k]
                assert a["n"]==a["shifts"][6] and a["high"]==a["upper"][6]
                assert a["floor"]==min(a["shifts"])
                assert a["strong"]==min(a["upper"])
                assert (a["complete"] is None)==(t["stop"]==len(a["pitch"]))
