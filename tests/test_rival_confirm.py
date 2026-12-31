"""CL1993. Recheck the independent replication conditions."""
import json
from pathlib import Path
import sys
import numpy as np
import pytest


@pytest.fixture(scope="module")
def check():
    sys.setrecursionlimit(max(7800,sys.getrecursionlimit()))
    from scripts.continual import rival_confirm_score as sc
    return sc


def test_locked_roster(check):
    data=json.loads(check.study.DECK.read_bytes())
    targets=data["deck"]["fingerprints"]
    assert data["seed"]==32199300 and len(set(targets.values()))==len(targets)==40
    assert len(data["deck"]["assessment"])==24
    for path in data["pins"]:
        if path.endswith("/allocation.json"):
            old=json.loads(Path(path).read_bytes())["deck"]["fingerprints"]
            assert set(targets).isdisjoint(old) and set(targets.values()).isdisjoint(old.values())
    assert all(check.earlier.digest(p)==d for p,d in json.loads(check.study.LOCK.read_bytes()).items())
    assert not any(91000000<=int(i)<=91099999 for i in targets)


def test_conjunctive_outcome(check):
    yours=dict(median=5,zeros=1,above_two=17)
    old=dict(median=4,above_two=17)
    assert check.qualifies(yours,old,dict(trim=1))
    for bad in (dict(median=4),dict(zeros=2),dict(above_two=16)):
        assert not check.qualifies({**yours,**bad},old,dict(trim=1))
    assert not check.qualifies(yours,old,dict(trim=0))


def test_no_shared_observation_or_role_paths(check):
    job=check.job
    orig=job.path("high",0)
    with check.study.fixed():
        assert job.path("high",0)!=orig
        for k in check.ROLES:
            assert all(p.parent==check.ROOT for p in check.proof.inputs(k)[0])
            assert job.path(k,0)==check.proof.inputs(k)[0][0]
    assert job.path("high",0)==orig


def test_reproduced_scores(check):
    d=json.loads(check.OUT.read_bytes())
    assert all(check.earlier.digest(p)==v for p,v in d["pins"].items())
    for name,row in d["data"].items():
        assert np.median(row["scores"])==row["median"]
        assert row["complete"]==len(row["scores"])==24
        assert row["reached_target"]==(row["median"]>=30 and row["zeros"]<=1)
        assert row["above_two"]==sum(x>2 for x in row["scores"])
        assert row["histories"][-1]==d["costs"][name]["gain"]["n"]
        assert row["optical"][0]["gain"]==0.
        assert row["opponent_misses"]+row["later"][0]==row["total"]
        with check.study.fixed():
            _,report,cuts=check.proof.inputs(name)
            proof=json.loads(report.read_bytes())
            assert row["scores"]==[r["score"] for r in proof["rows"]]
            with np.load(cuts) as f:
                assert len(f["index"])==row["shots"]+2*row["later"][0]
    assert check.qualifies(d["data"]["settle"],d["data"]["high"],d["pair"])==d["confirmed"]
