from unittest.mock import patch
import pytest
from scripts.continual import low_matches120_score as score


def panel(median=12,**kwargs):
    a=dict(median=median,max=100,above_two=23,zeros=0,complete=24,replies=.996)
    return {"physical":0,"unsupported":0,"data":a|kwargs}


def comparison(carry,reference,trim=2):
    diff={k:{"trim":trim} for k in ("frozen","reference")}
    return score.grade(dict(carry=carry,frozen=panel(7),reference=reference),diff)


def test_separate_acquisition_and_memory():
    v=comparison(panel(11),panel(12))
    assert v["learning"] and not v["acquisition"]
    v=comparison(panel(12),panel(11))
    assert v["learning"] and v["acquisition"] and not v["ambitious"]
    assert not comparison(panel(12),panel(11),0)["learning"]


def test_no_unsupported_or_stopped_matches():
    assert not comparison(panel(30)|{"unsupported":1},panel())["ambitious"]
    assert not comparison(panel(30,complete=23),panel())["ambitious"]
    assert not comparison(panel(30)|{"physical":1},panel())["learning"]


def test_dont_hide_immediate_failures_or_opponent_misses():
    r=comparison(panel(30,zeros=1),panel())
    assert not r["acquisition"] and r["ambitious"] and not r["measured"]
    assert not comparison(panel(30,replies=.989),panel())["ambitious"]


def test_advance_on_same_point_only():
    legs=[dict(tick=k,point=p,branch="low",hit=True,legal=True)
                for k,p in [(2,0),(9,0),(81,1)]]
    g=dict(trials=[dict(cue=t["tick"],branch="low",low_z=.87,low_prior=True) for t in legs])
    with patch.object(score.report.audit.score,"records",return_value=legs):
        assert score.usage([g],"carry")["used"]==dict(n=3,hit=3,legal=3,next=1,won_next=1)
        with pytest.raises(AssertionError):
            score.usage([g],"reference")


def test_unseen_keys_rejected_and_roster_independent():
    with pytest.raises(ValueError):
        score.app.controller("other")
    assert score.app.controller("carry")==score.app.controller("frozen")
    assert score.app.controller("carry")!=score.app.controller("reference")
    assert score.study.source.study==2120
    assert score.study.starts==24
