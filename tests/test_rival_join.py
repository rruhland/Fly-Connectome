import json
from types import SimpleNamespace
import numpy as np
import pytest

from scripts.continual import rival_join as j, rival_join_score as s
from scripts.continual.rival_join_live import Controller


def test_first_four_decisions_and_late_update(monkeypatch):
    actor=object.__new__(Controller)
    actor.move=SimpleNamespace(drive=np.zeros((45,5)))
    f=np.array([.25,.92,.36,.33,-2.,.18])
    actor.pending=(f,np.ones(6))
    actor.packet=np.arange(6.)
    actor.finish=78
    actor.models=None
    actor.practice=None
    actor.limits=None
    actor.current={}
    actor.mode="learned"
    called=[]
    def answer(x,y,models,limits,entry,tape):
        called.append((x,y))
        return tape+1.
    def update(x,first,now,weight,method):
        assert weight==1. and method=="unit"
        np.testing.assert_array_equal(first,1.)
        np.testing.assert_array_equal(now,np.arange(6.))
        return x*2
    monkeypatch.setattr(j.player.optics,"answer",answer)
    monkeypatch.setattr(j.player.optics,"update",update)
    monkeypatch.setattr(j.player.support.Controller,"command",lambda self,t,u:self.move.drive[t-self.finish])
    for k in range(4):
        assert not actor.command(78+k,None).any()
        assert not called
    assert actor.command(82,None).all() and actor.pending is None
    assert actor.command(83,None).all() and len(called)==1
    assert actor.current["fourth"]


@pytest.mark.parametrize("side,applies,outer",[(0.,False,False),(.13,True,False),
                                             (-.179,True,False),(.18,False,True)])
def test_approach_and_outer_mutually_exclusive(monkeypatch,side,applies,outer):
    actor=object.__new__(Controller)
    actor.move=SimpleNamespace(trigger=None)
    actor.strike=None
    actor.branch="wide"
    actor.packet=np.arange(6.)
    x=np.array([side,.92,.36,.33,-2.,.18])
    seen=[]
    monkeypatch.setattr(j.player.support.Controller,"cue",lambda *_:None)
    monkeypatch.setattr(j.player.inner,"change",lambda *args:seen.append(args))
    actor.cue(20,None,x)
    assert bool(seen)==applies and (actor.pending is not None)==outer
    if outer:
        actor.packet[:]=123.
        np.testing.assert_array_equal(actor.pending[1],np.arange(6.))
    actor.move.trigger=9
    actor.cue(120,None,x)
    assert actor.pending is None


@pytest.mark.parametrize("panel",j.pressure.PANELS)
def test_verified_carry(panel):
    d=json.loads((j.ROOT/"summary.json").read_bytes())["panels"][panel]
    assert s.assess(d)==d["checks"]
    rows=[j.job.read(j.ROOT/f"{panel}-{i}.json.gz") for i in range(24)]
    for a,b in zip(rows,rows[1:]):
        assert a["after"]==b["before"]
    count=sum(1 for a in rows for b in a["game"]["trials"] if b.get("fourth"))
    assert count==d["uses"]["revised"]>0
    assert d["uses"].get("brief",0)+d["uses"].get("offset",0)>0
    assert [a["game"]["returns"] for a in rows]==d["data"]["scores"]
    clear,_=s.score.shadow.checked(j.ROOT/f"clearance-{panel}.json",24,set())
    assert clear==d["clearance"]
    assert set(d["paired"])=={"settle","pressure","guarded"}
