"""Reissue rate feedback and compare the independent stop after loss of vision."""
from pathlib import Path
import json

import numpy as np
import pytest

from scripts.continual import soft_stop131_score as score
from scripts.continual.soft_stop131_panel import (study,inputs,motor,delivery,path,app)


def test_age_is_public_and_controlled():
    zeros=np.zeros(3)
    v=np.array([1.,-3.,2.])
    w=np.zeros(motor.N)
    w[8]=1.
    assert motor.raw(w,v,zeros,zeros,zeros,zeros,.02)==v.tolist()
    assert motor.raw(w,v,zeros,zeros,zeros,zeros,.10)[0]>1.
    with pytest.raises(ValueError):
        motor.raw(w,v,zeros,zeros,zeros,zeros,-.01)
    with pytest.raises(ValueError):
        motor.raw(w,v,zeros,zeros,zeros,zeros,np.nan)


@pytest.mark.parametrize("name",("high","middle"))
def test_fresh_memory_reissues_across_all_installations(name):
    models,pair,params=inputs(name,set())
    groups=delivery.read(path(name,0))["groups"]
    assert score.redo("carry",groups["carry"],models,pair,params)==3840
    assert all(a["command"]==b["command"] for a,b in zip(groups["carry"][::8],
                   groups["reset"][::8],strict=True))


@pytest.mark.parametrize("name",("high","middle"))
def test_hold_at_every_active_read(name):
    r=delivery.read(path(name,0))["groups"]["carry"][0]
    p,k,_,cfg=app.source.source(0,0)
    actual=score.early(p[0],k,cfg,np.array(r["command"],float),r["start"],r["end"])
    assert actual.shape==(r["end"]-r["start"],4)
    assert np.min(actual)>=0.
    assert (actual[:,0]<=actual[:,1]+1.e-10).all()
    assert (actual[:,2]<=actual[:,0]).all()
    assert actual[:,3].max()>34.


def test_pilot_continuation_is_fixed_and_later_grades_include_displacements():
    d=json.loads(score.OUT.read_bytes())
    assert delivery.pins(map(Path,d["pins"]))==d["pins"]
    for name,a in d["arms"].items():
        assert study.read(name,set())[2]["passed"]
        assert a["levels"]["160"]["reads"]==64*60*5
        assert a["screen"]["changes"]["old"]["3"]["lost"]>0
        assert a["levels"]["0"]["stops"]["carry"]["reads"]>=63
