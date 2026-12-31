from pathlib import Path
import gzip
import json

import numpy as np
import pytest

from scripts.continual import rate_distill as a


def test_imitate_and_feedback():
    y = np.array([[5.,0.,-3.]]*16)
    w = a.imitate([(7.,y)]*6)
    x = np.ones((16,35))
    z = a.apply(x,7.,w[None],np.zeros((1,3)))
    assert z.shape==(1,16,35)
    np.testing.assert_allclose(z[0,:,2::11],y,atol=.65)
    np.testing.assert_array_equal(z[0,:,3::11],0.)
    with pytest.raises(ValueError):
        a.apply(x,7.,w[None],np.zeros(3))


def test_online_memory_features_preserve_other_channels():
    x = np.random.default_rng(1944).normal(size=(22,35))
    w = np.ones((2,a.SIZE))
    v = a.apply(x,6.,w,np.array([[0.]*3,[1.,-1.,0.]]))
    assert (v[0,:6,2]<v[1,:6,2]).all()
    np.testing.assert_array_equal(v[0,:,24],v[1,:,24])
    np.testing.assert_array_equal(v[0,:,:2],x[:,:2])


def test_same_budget_and_distinct_controls():
    def read(k):
        p = Path("artifacts/cl1944_rate_distill")/(k+".json.gz")
        return json.loads(gzip.decompress(p.read_bytes()))
    b,c = (np.array(read(k)["model"]["pool"]) for k in ("adaptive","constant"))
    assert b.shape==c.shape==(46,a.SIZE)
    np.testing.assert_array_equal(b[0],c[0])
    assert b[:,-20:].any() and not c[:,-20:].any()
    data = read("results")
    assert len(data["rows"])==16
    for k,rows in data["rows"].items():
        for row in rows:
            if row["i"]%6==0:
                assert row["carry"]["pitch"]==row["reset"]["pitch"]
        n = np.array([r["carry"]["n"] for r in rows])
        ref = np.array([r["broad"]["n"] for r in rows])
        gains = (n-ref).reshape(4,6).sum(1)
        assert data["report"][k]["carry"]["omit_vs"][0]==sum(gains)-max(gains)
