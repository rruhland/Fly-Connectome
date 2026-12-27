import numpy as np
from scripts.continual import depth_rescue as study, depth_rescue_score as score


def test_response_history_has_a_switch_and_restoration():
    for i in range(0,24,4):
        for fn in (study.curves,lambda j:study.profile(j)[2:]):
            assert fn(i)==fn(i+1)==fn(i+3) and fn(i)!=fn(i+2)
        assert np.array(study.curves(i)).shape==(2,3,9)
        assert (np.array(study.curves(i))[:,:,-1]==1).all()


def test_no_outcome_or_timing_in_law():
    a,b,c,d = map(study.law,study.ROLES)
    assert a==dict(b,freeze=False)==dict(c,polarity=1)==dict(d,polarity=1)
    assert b["freeze"] and c["polarity"]==0 and d["polarity"]==-1


def test_holds_and_unique_trials():
    data = study.pair.read(score.RESULT)
    assert [r["seed"] for r in data["rows"]+data["holds"]]==list(range(188201,188229))
    for r in data["holds"]:
        for k in study.ROLES:
            h, = study.pair.read(study.path(r["i"],k))
            assert h["level"] is None and not any(t["started"] for t in h["trace"])


def test_complete_paths_and_control_identity():
    data = study.pair.read(score.RESULT)
    for r in data["rows"]:
        a = r["online"]
        assert set(r["receipts"])=={k for k in study.ROLES if study.use(r["i"],k)}
        if not a["shift"]:
            assert r["base"]==r["mirror"]==a
            continue
        for k in ("base","mirror"):
            assert r["first"][k]>=a["onset"]+a["switch"]+1
            assert r[k]["shift"]==a["shift"]


def test_timing_and_recovery_accounting():
    data = study.pair.read(score.RESULT)
    for k,n in zip(study.ROLES,[51,49,52,51],strict=True):
        stats = score.stats(data["rows"],k)
        assert stats["n"]==n
        for r in data["rows"]:
            m = r[k]
            assert m["active"]>=m["n"]>=m["floor"]==min(m["phases"])
            assert m["n"]==m["phases"][6] and len(m["phases"])==13
    assert data["stats"]["fixed"]["active"]==50


def test_identical_memory_then_gain_and_displacement():
    data = study.pair.read(score.RESULT)
    diffs = {r["seed"]:r["online"]["n"]-r["fixed"]["n"] for r in data["rows"]}
    assert {k:v for k,v in diffs.items() if v}=={188213:-1,188217:1,188222:2}
    assert data["stats"]["fixed"]["different"]==24
    assert data["stats"]["online"]["matched"]["measured"]["rapid"]==19
