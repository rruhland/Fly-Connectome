import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import arc_choice as motor

ROOT = Path("artifacts/cl1863_arc_choice")


def test_censored_zero_is_not_a_failed_movement():
    z = motor.Lesson(0,"censored",.63,None,None,None)
    fail = motor.Lesson(0,"short",.63,31.,.10,17.)
    assert not z.measured and fail.measured
    key = np.zeros((2,3))
    assert motor.retrieve([(key,"landing",fail),(key,"landing",z)],key)==0
    assert motor.retrieve([(key,"landing",fail)],key+1.01) is None


def test_chronology_and_unchosen_branch_is_never_called():
    k = np.zeros((2,3))
    a = motor.Lesson(2,"censored",.76,78.,.10,88.)
    b = motor.Lesson(1,"slow",.77,82.,.08,77.)
    batch = [(k,dict(landing=a,governed=b)),(k,dict(landing=b,governed=a))]
    x,y = motor.fit([batch])
    np.testing.assert_array_equal(y,[1,1])
    calls = []
    def reveal(action):
        calls.append(action)
        return a
    decisions = motor.history((x,y),[(k,reveal),(k,reveal),(k+3,reveal),(k,reveal)],"learn")
    assert calls==["landing","governed","landing","governed"]
    assert [d["source"] for d in decisions]==[None,0,None,1]


def test_fit_targets_and_retrieval_have_different_information():
    m = json.loads(gzip.decompress((ROOT/"memory.json.gz").read_bytes()))
    assert set(m["models"])=={"height","balance"}
    a,b = m["models"].values()
    assert len(a["x"])==len(b["x"])==88
    assert a["y"]!=b["y"]
    d = np.array(a["x"])
    nominal = (d,np.array(a["y"]))
    x = d[0].copy()
    x[6:] += 3.
    assert motor.associate(nominal,x,True)==motor.associate(nominal,d[0],True)


def test_new_release_decisions_and_selected_motion_grades():
    data = json.loads(gzip.decompress((ROOT/"results.json.gz").read_bytes()))
    assert len(data["rows"])==24 and len(data["holds"])==4
    for role in motor.ROLES:
        scores = []
        for r in data["rows"]:
            decision = r["choice"][role]
            assert decision["source"] is None or decision["source"]<r["i"]%4
            if role!="governed" and r["i"]%4==0:
                assert decision["action"]=="landing"
            v = r[decision["action"]]
            assert v["n"]==v["phases"][6] and v["floor"]==min(v["phases"])
            assert v["high"]==v["high_phases"][6] and v["strong"]==min(v["high_phases"])
            scores.append(v["n"])
        assert data["stats"][role]["scores"]==scores
        assert data["stats"][role]["n"]==sum(scores)


def test_inactive_records_fail_wrist_check_before_first_encounter():
    d = json.loads(gzip.decompress((ROOT/"activation.json.gz").read_bytes()))
    rejected = [x for x in d["rows"] if not x["started"]]
    assert len(rejected)==5
    for r in rejected:
        assert not r["side"] and r["t"]<r["first"]
        assert r["path"][-1]["broken"] and not r["path"][-2]["broken"]
        assert r["path"][-2]["x"]<1.25<r["path"][-1]["x"] and r["path"][-1]["span"]<=.085
    assert max(r["path"][-1]["x"] for r in d["rows"] if r["started"])<.62
