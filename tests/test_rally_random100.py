from unittest.mock import patch
from pathlib import Path
import json

import pytest
from scripts.continual import rally_random100 as launch, rally_random100_score as score
from scripts.continual import rally_random100_native as report


def result(median,zeros=0,overlap=0,past=20):
    return dict(data=dict(median=median,above_two=past,complete=24,zeros=zeros,replies=1.,max=101),
        cost=dict(unsupported=0),clearance=dict(games_affected=overlap))


def test_grade_distinguishes_carry_and_prior():
    data=dict(carry=result(9),frozen=result(8,past=22),reference=result(6))
    diff=dict(reference=dict(trim=2),frozen=dict(trim=4))
    row=score.grade(data,diff)
    assert row["ahead_previous"] and not row["ahead_frozen"] and not row["milestones"]
    data["carry"]=result(30,1,past=23)
    data["reference"]=result(6,2)
    assert score.grade(data,diff)["milestones"]
    data["carry"]=result(30,1,1)
    assert not score.grade(data,diff)["milestones"]
    data["carry"]=result(30,2)
    assert not score.grade(data,diff)["milestones"]


def test_comparison_restores_previous_player():
    with patch.object(launch.parent,"controller",lambda name:lambda actor,model:(name,actor,model)):
        assert launch.controller("reference")("player",("old","skill"))==("carry","player","old")
        assert launch.controller("carry")==launch.controller("frozen")==launch.base.learner
        with pytest.raises(ValueError):
            launch.controller("other")


def test_stream_is_read_only_and_independent():
    study=launch.declared()
    intent=json.loads(study.declaration.read_bytes())
    assert intent["roles"]==list(launch.ROLES)
    deck=study.checked(intent["donor"])
    cards=deck["assessment"]
    assert len(cards)==24 and all(q["id"]>=1<<51 for q in cards)
    assert len({q["reply_seed"] for q in cards})==24
    with pytest.raises(ValueError):
        study.checked({})


def test_partial_cannot_finalize():
    for n in (0,24):
        with pytest.raises(ValueError):
            report.warm("carry",n)


def test_milestones_have_distinct_denominators():
    d=score.distribution([0,1,2,3,9,10,29,30])
    assert (d["zero"],d["past_two"],d["ten"],d["thirty"])==(1,5,3,1)
