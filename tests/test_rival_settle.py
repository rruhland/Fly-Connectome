"""CL1987. Check the live pairing against the same order and verified controls."""
import json
import sys
from copy import deepcopy
import numpy as np
import pytest


@pytest.fixture(scope="module")
def audit():
    sys.setrecursionlimit(max(sys.getrecursionlimit(),7600))
    from scripts.continual import rival_settle_score as verify
    return verify


def test_unwind_study(audit):
    job=audit.live.job
    roles,roster,get=job.ROLES,job.roster,job.path
    with audit.live.protocol():
        assert job.controller("settle") is audit.live.held.Controller
        assert job.ROLES==("settle",)
        assert audit.scoring.proof.inputs("settle")==audit.live.inputs("settle")
    assert (job.ROLES,job.roster,job.path)==(roles,roster,get)


def test_independent_witness(audit):
    results=json.loads(audit.OUT.read_bytes())
    assert all(audit.earlier.digest(f)==h for f,h in results["pins"].items())
    paths,replay,cuts=audit.live.inputs("settle")
    games=json.loads(replay.read_bytes())["rows"]
    s=results["data"]
    assert s["scores"]==[r["score"] for r in games]
    assert s["total"]==181 and s["median"]==7 and s["above_two"]==20 and s["zeros"]==0
    assert sum(x>=10 for x in s["scores"])==8 and not s["reached_target"]
    assert s["complete"]==len(games)==len(paths)==24
    with np.load(cuts) as f:
        assert len(f["index"])==s["shots"]+2*s["later"][0]
    assert results["costs"]["images"]==sum(r["images"] for r in games)
    assert s["histories"][-1]==results["costs"]["gain"]["n"]
    assert all(b>a for a,b in zip(s["histories"],s["histories"][1:]))


def test_first_move_cannot_borrow_a_later_picture(audit):
    a=audit.read(audit.live.inputs("settle")[0][0])["game"]
    b=audit.read(audit.live.job.path("high",0))["game"]
    assert audit.effect([a],[a])["rows"][0]["change"] is None
    r=audit.effect([a],[b])["rows"][0]["change"]
    assert r["early"] and r["paired"] and r["leg"]==3
    c=deepcopy(b)
    c["samples"][0][1]=None
    assert c["samples"]!=b["samples"]
    with pytest.raises(AssertionError):
        audit.effect([a],[c])


def test_shared_assessment_trade(audit):
    results=json.loads(audit.OUT.read_bytes())
    first=results["pair"]["high"]
    assert (first["longer"],first["shorter"],first["net"],first["trim"])==(11,9,32,19)
    old=json.loads(audit.scoring.OUT.read_bytes())
    for name,r in results["pair"].items():
        pairs=zip(results["data"]["scores"],old["data"][name]["scores"],strict=True)
        assert [u-v for u,v in pairs]==[x["delta"] for x in r["rows"]]
