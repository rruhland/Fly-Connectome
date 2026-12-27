from pathlib import Path
import gzip
import json
import numpy as np
import pytest
from scripts.continual import velocity_memory as policy

ROOT = Path("artifacts/cl1914_velocity_memory")


def read(name):
    return json.loads(gzip.decompress((ROOT/(name+".json.gz")).read_bytes()))


def test_individual_rate_readout():
    w = np.zeros((2,policy.K,3))
    w[1,:,1] = 1.
    x = np.random.default_rng(789).normal(size=(20,35))
    y = policy.issue(x,7.,6,w)
    np.testing.assert_array_equal(y[:,:,:2],np.broadcast_to(x[:,:2],(2,20,2)))
    np.testing.assert_array_equal(y[1,:6],x[:6])
    assert np.all(y[1,6:,13]>0) and np.all(y[1,6:,2]==0) and np.all(y[1,6:,24]==0)
    np.testing.assert_allclose(y[:,:12],policy.issue(x[:12],7.,6,w))
    with pytest.raises(ValueError):
        policy.issue(x,7.,21,w)


def test_practice_choices():
    d = read("bank")
    assert len(d["donors"])==32 and all(i%6<4 for k,i in d["donors"])
    for name,j in d["choice"].items():
        rows = [r for r in d["records"] if name in ("both",r["law"])]
        assert all(r["i"]%6<4 for r in rows)
        assert j==np.argmax(np.mean([r["value"] for r in rows],0))


def test_nested_constraints():
    d = read("results")
    assert len(d["rows"])==48
    for group in d["pairs"].values():
        for r in group:
            scores = np.array(r["scores"])
            restricted = np.array(r["totals"])
            assert np.all(np.diff(restricted,axis=0)<=0)
            assert np.all(restricted[:,1]>=restricted[:,0])
            assert restricted[0,0]==np.max(scores.sum(0))
            assert restricted[0,1]==scores.max(1).sum()


def test_law_only_in_oracle():
    for row in read("results")["rows"]:
        assert row["informed"]==row[row["panel"]]
        for k in ("constant","speed","both"):
            prior = row["start"]+row["cut"]
            assert row[k]["pitch"][:prior]==row["base"]["pitch"][:prior]
