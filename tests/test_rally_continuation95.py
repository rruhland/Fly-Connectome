from types import SimpleNamespace
import numpy as np
import pytest

from scripts.continual import rally_continuation95 as game, rally_continuation95_score as score
from scripts.continual import rally_continuation95_prefix as warm


def candidate(median,above,zero=0,overlap=0):
    return dict(data=dict(complete=24,replies=1.,median=median,above_two=above,zeros=zero,max=60),
                cost=dict(unsupported=0),clearance=dict(games_affected=overlap))


def test_advance_and_learning_are_distinct():
    data=dict(carry=candidate(9,20,2),frozen=candidate(9,21,2),previous=candidate(5,18,2))
    diff=dict(previous=dict(trim=8,new_zero=0),frozen=dict(trim=10))
    g=score.grade(data,diff)
    assert g["progress"] and not g["memory"] and not g["matches_target"] and not g["fresh"]
    diff["previous"]["new_zero"]=1
    assert not score.grade(data,diff)["progress"]
    data["carry"]=candidate(16,22,0,1)
    assert not score.grade(data,diff)["valid"]


def test_alignment_at_matching_legs(monkeypatch):
    rows=[("opening",True),("wide",True),("wait",True),("wide",False)]
    records=[dict(tick=i,branch=k,hit=True,point=0,legal=legal) for i,(k,legal) in enumerate(rows)]
    monkeypatch.setattr(score.audit.score,"records",lambda _:records)
    log=[dict(cue=1,branch="wide",wide_prior=True),dict(cue=3,branch="wide",wide_prior=False)]
    s=score.usage([dict(trials=log)])
    assert s["used"]==dict(n=1,hit=1,legal=1,next=1,next_return=1)
    assert s["kept"]==dict(n=1,hit=1,legal=0,next=0,next_return=0)


def test_holdout_and_proof_guard():
    for n in (0,24):
        with pytest.raises(ValueError):
            warm.warm("carry",n)
    with pytest.raises(ValueError):
        with game.court("future"):
            pass


def test_only_supported_wide_changes_after_first_four():
    m=game.wide
    actor=m.Wide.__new__(m.Wide)
    actor.skill=SimpleNamespace(banks=[1],limits=[10])
    def step(*_):
        actor.stroke.frames.append(None)
        return np.ones(5)
    actor.stroke=SimpleNamespace(step=step,frames=[],front=False,reads=[(0,0)])
    actor.use=actor.cost=None
    with game.patch.object(m,"estimate",lambda *_:9.):
        for _ in range(m.motor.K):
            np.testing.assert_array_equal(actor.step(None,None,None,np.zeros(5)),0.)
        np.testing.assert_array_equal(actor.step(None,None,None,np.zeros(5)),1.)
