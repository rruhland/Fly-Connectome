"""CL1990. Honest use of exact histories, within-game learning and resets."""
import json
import sys
from types import SimpleNamespace
import numpy as np
import pytest


@pytest.fixture(scope="module")
def sc():
    sys.setrecursionlimit(max(7600,sys.getrecursionlimit()))
    from scripts.continual import rival_retention_score as scoring
    return scoring


def test_counterfactual_must_start_over_on_first_difference(sc):
    class Trial:
        def __init__(self):
            self.ordinary=SimpleNamespace(phase=0,requests=[],player=SimpleNamespace(memory=SimpleNamespace(n=0)))
            self.samples=[]
            self.trials=[]
        def point(self):
            pass
        def wants_view(self):
            return False
        def step(self,*arg):
            self.ordinary.phase+=1
            return np.zeros(5)
    g=dict(samples=[],points=[dict(obs=[(False,None,[],[])],actions=[[0.]*5])])
    assert sc.job.exact(Trial(),g)["history"]==0
    g["points"][0]["actions"][0][1]=np.nextafter(0.,1.)
    assert sc.job.exact(Trial(),g) is None
    g["samples"]=[[0,None]]
    a=Trial()
    assert sc.job.exact(a,g) is None and a.ordinary.phase==0


def test_independent_controls(sc):
    out=json.loads(sc.OUT.read_bytes())
    assert set(out["data"])==set(sc.ROLES)
    assert all(sc.earlier.digest(k)==h for k,h in out["pins"].items())
    for name,record in out["data"].items():
        s,pair=record["data"],record["pair"]
        assert s["complete"]==len(s["scores"])==24
        report=json.loads((sc.ROOT/f"{name}.json").read_bytes())
        assert s["scores"]==[r["score"]for r in report["rows"]]
        assert [r["i"] for r in pair["rows"] if r["change"] is None]==record["repeated"]
        assert all(not r["delta"] for r in pair["rows"] if r["change"] is None)
        for i in range(24):
            turns=[t for t in s["optical"] if t["game"]==i]
            assert turns[0]["gain"]==0.
            if name=="settlefixed":
                assert all(not r["gain"] and not r["changed"] for r in turns)
                assert not s["histories"][i]
            else:
                assert 0<s["histories"][i]<=len(turns) and 0 in record["repeated"]
        assert pair["net"]==sum(r["delta"] for r in pair["rows"])
        assert pair["timing"]==0
    assert out["data"]["highreset"]["data"]["total"]==120


def test_reject_undefined_resets(sc):
    with pytest.raises(ValueError):
        sc.summary("carry",[])
    with pytest.raises(ValueError):
        sc.job.opponent("settle-stale")
