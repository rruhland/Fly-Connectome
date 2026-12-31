"""CL1997. Preserve exposure windows and recheck physically attained powers."""
import gzip
import json
import numpy as np
import pytest

from scripts.continual import weak_room_score as result
from scripts.continual.weak_room_score import probes,search,ROOT


def test_integer_room_under_extreme_mutations():
    rng=np.random.default_rng(712)
    a=search.issued(rng.normal(0.,26.,size=(73,90,3)))
    assert np.array_equal(a,a.round()) and np.abs(a).max()==34.
    v=np.diff(a,axis=1,prepend=np.zeros_like(a[:,:1]))
    assert np.max(abs(v))==8.
    assert np.max(abs(np.diff(v,axis=1,prepend=np.zeros_like(v[:,:1]))))==4.
    assert not a[:,:,[0,4]].any()


def test_clock_does_not_change_physics():
    for i,flags,p,row in search.profiles(set()):
        base=p.copy()
        x,b=probes.scenario("earlier",p,flags,row)
        assert b["end"]==row["end"] and b["start"]==row["start"]-int(row["active"])
        y,c=probes.scenario("firmer",p,flags,row)
        assert c["start"]==row["start"] and c["end"]==row["end"]
        np.testing.assert_array_equal(x,base)
        assert set(np.nonzero(y!=p)[0]) <= {109,142,143}
        z,d=probes.scenario("pair",p,flags,row)
        q,_=probes.scenario("faster",y,flags,row)
        np.testing.assert_array_equal(z,q)
        np.testing.assert_array_equal(p,base)
    with pytest.raises(ValueError):
        probes.scenario("faster_all",p,flags,row)


def test_unactivated_record_never_optimizes():
    missing=[]
    for i,flags,p,row in search.profiles(set()):
        data=json.loads(gzip.decompress((ROOT/f"reach-{i}.json.gz").read_bytes()))
        s=data["teacher"]
        assert all(data["history"][j][0]>=data["history"][j-1][0] for j in range(1,len(data["history"])))
        if not row["active"]:
            missing.append(i)
            assert not data["alternatives"] and not data["history"] and not np.any(s["command"])
        else:
            assert len(data["history"])==60 and len(data["alternatives"])==9
            assert not np.any(s["command"][:row["start"]])
        assert s==search.audit(p,row["start"],row["end"],s["command"])
    assert len(missing)==1


def test_all_controls_and_consecutive_scoring():
    z=json.loads(result.OUT.read_bytes())
    assert all(search.sha256(search.Path(p).read_bytes()).hexdigest()==h for p,h in z["pins"].items())
    r=z["data"]
    assert r["curve"]["runs"][:3]==[9,0,0]
    assert r["teacher"]["runs"][:3]==[12,1,0]
    assert r["teacher"]["timing"][1]==0
    assert r["firmer"]["teacher"]["timing"]==[16,3,1]
    for name in probes.LEVELS:
        d=r[name]
        assert d["curve"]["runs"][1]==0
        t=d["teacher"]
        assert t["n"]==18
        for i,k in enumerate(("1","2","3")):
            paired=d["changes"][k]
            assert t["runs"][i]==r["teacher"]["runs"][i]+len(paired["gained"])-len(paired["lost"])
            assert t["timing50"][i]<=t["timing"][i]<=t["runs"][i]
        np.testing.assert_allclose(t["offset_ms"],[-10,-5,0,5,10],atol=1.e-9)
