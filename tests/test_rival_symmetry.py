"""CL1995. Reflection equivariance, honest chronology and matched starts."""
import sys
import json
import numpy as np
import pytest


@pytest.fixture(scope="module")
def report():
    sys.setrecursionlimit(max(7600,sys.getrecursionlimit()))
    from scripts.continual import rival_symmetry_score as score
    return score


def sample(gen,i):
    a=gen.normal(size=7)
    b=gen.normal(size=12)
    y=gen.normal(size=6)
    return (a,b),y


def test_reflection_and_sequential_rank_one(report):
    l=report.archive.learner
    rng=np.random.default_rng(9520)
    records=[sample(rng,i) for i in range(10)]
    a=l.Learner(records[:6])
    x,z=sample(rng,3)[0]
    for q,y in records[6:]:
        a.observe(q,y)
    assert a.n==4
    b=l.Learner(records)
    v=a.predict((x,z))
    np.testing.assert_allclose(v,b.predict((x,z)),rtol=0.,atol=2.e-13)
    np.testing.assert_allclose(a.predict((-x,z)),v*[-1,1,1,-1,1,1])
    with pytest.raises(ValueError):
        a.observe(q,[np.nan]*6)
    assert a.n==4


def test_no_undelivered_pixels(report):
    f=report.archive.learner.describe
    ball=[[0.,-.72,1.57,.15,2.4,.6]]*5
    lens=[[320.,95.,.15,42.,12.,.7,550.],None,None,None,None]
    x=f(ball,lens)
    lens[-1]=[340.,190.,.15,42.,18.,.7,55.]
    np.testing.assert_array_equal(x[0],f(ball,lens)[0])
    np.testing.assert_array_equal(x[1],f(ball,lens)[1])
    assert f([None]*5,lens) is None and f(ball,[None]*5) is None


def test_all_clips_and_disclosed_difference(report):
    d=json.loads(report.OUT.read_bytes())
    assert report.pins(d["pins"])==d["pins"]
    assert d["practice"]==[159,598,598]
    for name,p in d["data"].items():
        assert p["results"]["all"]["online"]["mae"][0]<p["results"]["all"]["original"]["mae"][0]
        if name=="frozen":
            continue
        assert p["n"]+len(p["excluded"])==p["results"]["all"]["online"]["n"]
        for label in ("nominal","all_heights"):
            roles=p[label]
            for k,u in roles.items():
                assert u["scored"]==roles["settle"]["scored"]+len(u["saved"])-len(u["lost"])
    s=d["data"]["settle"]
    assert s["excluded"][0]["errors"][0][:2]==["learner_racket","table"]
    assert s["nominal"]["full"]["scored"]+1<s["nominal"]["settle"]["scored"]


def test_public_selector_guard(report):
    select=report.guard.motion.choose.select
    old=np.array([.20,1.25,.48,-.25,-3.3,-.53])
    assert select(old,-old,"full") is old
    assert select(None,None,"fixed") is None
    with pytest.raises(ValueError):
        select(old,None,"delayed")
