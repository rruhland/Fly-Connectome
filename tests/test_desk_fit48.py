import json
import numpy as np
import pytest
from scripts.continual import desk_fit48 as s


def test_selection_only_sees_acquisition():
    with np.load(s.ROOT/"fit.npz") as d:
        x,y = d["candidates"],d["measurements"]
    data = json.loads((s.ROOT/"selection.json").read_bytes())
    best, group = s.shortlist(x,y[:,:4])
    assert (best,group)==(data["best"],data["chosen"])
    assert len(set(group))==8
    with pytest.raises(ValueError):
        s.shortlist(x,y)


def test_batch_parameterization_equivalent_to_one_lane():
    x = s.candidates()[0:27]
    p,v = np.array([.0,.02,.155]),np.array([0.,-.1,-1.6])
    batch = s.parameters(x,p,v)
    for row,r in zip(batch,x,strict=True):
        q = s.c.stationary(s.drops.models()[0][int(r[4])],p,v,(r[3],0.,0.),tilt=np.deg2rad(r[2]))
        q[[106,109,141,142,143]] = [0.,r[6],r[5],r[7],r[8]]
        np.testing.assert_allclose(row,q,rtol=0.,atol=1.e-14)


def test_interpolation():
    clock = np.arange(4.)
    values = np.stack([np.stack([clock, clock*2.],axis=1)]*2)
    t = np.array([[.5,2.25],[.25,3.]])
    result = s.sample(clock,values,t)
    np.testing.assert_array_equal(result[:,:,0],t)
    np.testing.assert_array_equal(result[:,:,1],2.*t)


def test_unsupported_incoming_is_charged():
    f,q = s.observations()[51]
    x = s.candidates()[0:1]
    incoming = {tuple(x[0,:2]):np.array([[0.,0.,0.],[0.,0.,-1.]])}
    r = s.score(x,f,q,incoming)[0]
    assert r[0]==7. and not r[1] and not r[2] and not r[-1]
