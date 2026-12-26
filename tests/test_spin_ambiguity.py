"""CL1439. Cheap pure-function tests and checks on pinned diagnostic outputs."""
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.continual import spin_ambiguity as probe
from scripts.continual import spin_impulse as impulse


def test_menu_and_limits():
    assert len(probe.MENU)==125 and probe.COMMON.sum()==5
    assert len(np.unique(probe.MENU,axis=0))==125
    u=np.zeros((12,5),int)
    u[:,1:4]=np.array([0,8,16,24,32,34,26,18,10,2,2,2])[:,None]
    edited=probe.edits(u,np.zeros(5),3,10)
    assert np.all(edited[:,:3]==u[:3])
    assert np.all(edited[:,10:]==edited[:,9:10])
    assert np.all(edited[:,3,1:4]>=20)
    assert np.any(edited[:,:,1]!=edited[:,:,2])
    np.testing.assert_array_equal(edited[0],u)


def test_revisions_ignore_unreleased_or_expired():
    def t(n,started=True,stopped=False,label=None):
        return dict(started=started,stopped=stopped,choice=True,
                    effect=dict(n=n,label=label,request={"time":.7}))
    tape=[t(1,False,label=1),t(0),t(1),t(1,label=0),t(1,label=2),
          t(2,label=1,stopped=True)]
    assert probe.revisions(tape)=={"start":1,"revision1":3}


def test_intersection_is_stricter_than_independent_choice():
    a,b=np.array([1,0,2]),np.array([1,2,0])
    assert probe.agreement(a,b,1)["original"]
    assert probe.agreement(a,b,2)["conflict"]
    assert not probe.agreement(a,b,3)["conflict"]


def test_contributions_include_only_remaining_time():
    hits=np.array([[-.5,.2,-.2,.1,0],[-.2,.1,-.3,.3,0]])
    parts=impulse.split(.1,hits,.4,-80.)
    np.testing.assert_allclose(parts["normal"],[150,20])
    np.testing.assert_allclose(parts["tangent"],[-60,-10])
    np.testing.assert_allclose([parts["travel"],parts["geometry"]],[70,10])


def test_pins_and_summary():
    for filename,module in (("results.json",probe),("impulses.json",impulse)):
        saved=json.loads((probe.ROOT/filename).read_text())
        for p,digest in saved["pins"].items():
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest,p
        for history,rows in saved["rows"].items():
            summary=(probe.summary if module is probe else impulse.stats)(rows)
            assert json.loads(json.dumps(summary))==saved["stats"][history]
    primary=json.loads((probe.ROOT/"results.json").read_text())
    assert [primary["stats"][h]["hits"] for h in probe.HISTORIES]==[33,24]
    assert all(v["worst"]<1e-7 for v in primary["audit"].values())


def test_crossing_and_subset_invariants():
    primary=json.loads((probe.ROOT/"results.json").read_text())
    secondary=json.loads((probe.ROOT/"impulses.json").read_text())
    for history,rows in primary["rows"].items():
        for r,aux in zip(rows,secondary["rows"][history],strict=True):
            assert r["seed"]==aux["seed"]
            paired=r["paired"]
            for goal in ("second","pair"):
                assert paired["all"][goal]["count"]>=paired["common"][goal]["count"]
            if not r["edge"]:
                continue
            assert r["end"]=="edge" and r["runs"]==r["contacts"]-1
            assert r["radius"]>76
            np.testing.assert_allclose(np.hypot(r["x"],r["y"]),r["radius"])
            parts=impulse.split(aux["launch_vy"],np.array(aux["hits"]),r["time"],r["y"])
            assert parts==aux["parts"]
            for v in r["opportunity"].values():
                for k in ("touch","power","best"):
                    assert v["all"][k]>=v["common"][k]
                assert v["all"]["radius"]<=v["common"]["radius"]
