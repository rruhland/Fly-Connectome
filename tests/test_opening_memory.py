from pathlib import Path
import json
import gzip

import numpy as np
import pytest

from scripts.continual import opening_memory as m


def test_read_normalized_and_quiet():
    a = m.read(np.array([[2.,-2.,1.]]),np.array([[5.,-5.,1.]]))
    np.testing.assert_allclose(a,0.)
    with pytest.raises(ValueError):
        m.read(a,a[0])


def test_public_observation_multiplies_only_baseline():
    x = np.random.default_rng(1).normal(size=(12,35))
    w = np.ones((2,m.SIZE))
    w[:,:len(m.CENTERS)] = 0.
    y = m.apply(x,7.,w,np.array([[0.,0.,0.],[.4,-.4,0.]]))
    np.testing.assert_array_equal(x,y[0])
    assert (y[1,:,2]>x[:,2]).all()
    assert (y[1,:,13]<x[:,13]).all()
    np.testing.assert_array_equal(y[1,:,24],x[:,24])


def test_clocks_and_resets():
    p = Path("artifacts/cl1942_opening_memory")
    d = json.loads(gzip.decompress((p/"results.json.gz").read_bytes()))
    c = json.loads(gzip.decompress((p/"change.json.gz").read_bytes()))
    for key,rows in d["rows"].items():
        last = first = None
        touched = []
        for r in rows:
            if r["i"]%6==0:
                first = last = None
            read = np.array(r["read"])
            np.testing.assert_array_equal(read[2],0.)
            if last is None:
                np.testing.assert_array_equal(read,0.)
                assert r["carry"]["pitch"]==r["reset"]["pitch"]
            else:
                np.testing.assert_array_equal(read[1],last[1])
                np.testing.assert_array_equal(read[3],-last[3])
                np.testing.assert_array_equal(read[4],first[4])
            if r["lesson"] is not None:
                last = np.array(r["lesson"])
                if first is None:
                    first = last
            if r["carry"]["pitch"]!=r["reset"]["pitch"]:
                touched.append(r["i"])
        assert touched==[r["i"] for r in c["values"][key]]
