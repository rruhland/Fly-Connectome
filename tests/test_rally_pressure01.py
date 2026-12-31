"""CL2101. Direct package, causal updates and historical comparator checks."""
import json
import numpy as np
import pytest

from scripts.continual import rally_pressure01_player as player
from scripts.continual import rally_pressure01_transfer as trial
from scripts.continual import rally_pressure01_support as support
from scripts.continual.rally_pressure01_develop import stage,history,ROOT,score

@pytest.fixture(scope="module")
def skill():
    files=set()
    output=player.load(files)
    assert not any("carry-" in str(p) or "cuts-" in str(p) or ".json" in str(p) for p in files)
    return output


def test_same_memory_can_be_frozen_without_changing_the_prior(skill):
    writable=player.Memory(skill)
    fixed=player.Memory(skill,writes=False)
    assert writable.signature()["digest"]==fixed.signature()["digest"]
    public=next(stage.stream("earlier",set()))[1]
    assert not fixed.observe(public)
    assert writable.observe(public)
    assert writable.signature()["rows"]==[403,403]
    assert fixed.signature()["rows"]==[402,402]
    assert len(skill.maps[8].keys)==402
    assert not writable.observe(dict(public,x=[None]*len(public["x"])))


def test_both_reflections_preserve_measured_terminal_state():
    v=np.linspace(-.6,.65,11)
    for side in (1.,-1.):
        a=player.fit.convert(v,side)
        np.testing.assert_allclose(player.fit.convert(a,side),v,atol=1.e-14)


def test_support_rejects_short_moves_and_low_edge():
    example=dict(d=.5,cost=4.,t=10.,margin=np.array([.021,.04]))
    assert support.credible(example)
    for kw in [dict(t=8.9),dict(t=28.),dict(d=1.),dict(cost=16.),dict(margin=[.04,-.005])]:
        assert not support.credible({**example,**kw})


def test_paid_response_moves_immediately_and_is_prefix_causal(skill):
    source=history.read(ROOT/"load.json.gz")
    record=source["rows"][0]
    meta,p,_,u,_=next(a for a in stage.stream("reuse",set()) if a[0]["index"]==record["index"])
    assert player.early.eligible(p["q"][0],p["ref"][0],p["f"])
    memory=player.Memory(skill,mode="combined")
    a=memory.start(source["limits"],p["f"])
    hold=memory.signature()
    command=a.step(p["x"][0],p["q"][0],p["ref"][0],u[0])
    assert a.loaded and a.takeover and np.max(abs(command))<=.8
    assert not np.array_equal(command,u[0])
    np.testing.assert_allclose(command,score.value(record,"paid")["tape"][0],atol=1.e-7)
    assert memory.signature()==hold and not memory.finish()


def test_integration_preserves_unmodified_commands_and_releases_recovery(skill):
    class Ordinary:
        def __init__(self):
            self.pressure=player.Memory(skill)
            self.requests=[]
            self.recovering=False
            self.player=type("Player",(),dict(f=np.array([.1,1.,.41,.1,-4.,.3])))()
    class Base:
        def __init__(self):
            self.ordinary=Ordinary()
            self.limits=np.array([[.08]*5,[-2.]*5,[2.]*5])
        def point(self):
            pass
        def step(self,receipt,x,q,ref,view):
            if receipt:
                self.ordinary.requests.append({})
            return np.full(5,.15)
    test=player.extend(Base)()
    test.point()
    q=np.zeros(5)
    np.testing.assert_array_equal(test.step(True,None,q,q,None),np.full(5,.15))
    assert test.ordinary.pressure.current is not None
    test.ordinary.recovering=True
    np.testing.assert_array_equal(test.step(False,None,q,q,None),np.full(5,.15))
    assert test.ordinary.pressure.current is None


def test_historical_archive_includes_all_exposures_and_debt():
    lock=json.loads(trial.LOCK.read_bytes())
    assert lock["diagnosis"] and not lock["admit"]
    assert not any("cl2095_" in p for p in lock["pins"])
    summary=json.loads((ROOT/"evidence-development.json").read_bytes())
    base,main,combined=(summary["roles"][k]["all"] for k in ("archive","carry","combined"))
    assert base["n"]==main["n"]==combined["n"]==346
    assert (base["wins"],main["wins"],combined["wins"])==(298,305,308)
    assert combined["overlap"]==base["overlap"]==lock["inherited"]
    assert not combined["shift"]["displaced"]
    assert not summary["roles"]["combined"]["activated"]["overlap"]
    assert len(summary["overlapping_cues"])==3


def test_confirmed_transfer_has_no_roster_or_other_player_history():
    data=history.read(trial.TRANSFER)
    assert len(data["rows"])==310 and sum(r["won"] for r in data["rows"])==286
    for p in data["pins"]:
        assert "allocation.json" not in p and "cl2100_" not in p
        if "cl2095_" in p:
            assert "/carry-" in p or "/cuts-carry.npz" in p
    assert data["checks"]==3*sum(len(r["results"]) for r in data["rows"])
    for r in data["rows"]:
        assert (score.grade(r,"archive")["hit"],score.earned(r,"archive"))==(r["hit"],r["won"])
        for role in data["roles"]:
            if r["issued"][role] is None:
                assert r["roles"][role]=="archive"


def test_release_combined_exposure_is_counted_once():
    d=json.loads((ROOT/"evidence-transfer.json").read_bytes())
    a,b,c=(d["roles"][k]["all"] for k in ("archive","carry","combined"))
    assert not d["overlapping_cues"] and c["used"]==b["used"]+d["load"]["paid"]["n"]
    assert [a["wins"],b["wins"],c["wins"]]==[286,286,285]
    assert c["stable"]==273 and c["shift"]["trimmed"]==-2
    assert not c["overlap"]
    assert d["checks"]["successor"]["combined"]["updates"]==303
