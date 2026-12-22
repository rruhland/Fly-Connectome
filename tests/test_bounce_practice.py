from dataclasses import dataclass
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing import practice


@dataclass
class Settings:
    speed_degrees: float = 10.
    acceleration: int = 100

    def validate(self):
        assert self.speed_degrees==35. and self.acceleration==100


class Stream:
    def __enter__(self):
        return self

    def __exit__(self,*args):
        pass

    def read(self):
        return {"table":[],"arm":[]}


def commands(monkeypatch, choices, *, cancel=False):
    calls = []
    responses = iter(choices)
    def prompt(_):
        try:
            return next(responses)
        except StopIteration:
            raise EOFError
    def trial(*args):
        calls.append(args[-1])
        if cancel:
            raise KeyboardInterrupt
    def arm(joints):
        calls.append("arm")
        f.owned.update(joints)
    def release():
        calls.append("release")
        f.owned.clear()
    f = SimpleNamespace(owned=set(), arm=arm, release=release,
                        pause=lambda:calls.append("hold"))
    monkeypatch.setattr("builtins.input",prompt)
    monkeypatch.setattr(practice,"Feed",Stream)
    monkeypatch.setattr(practice,"survey",lambda *args:object())
    monkeypatch.setattr(practice,"one",trial)
    practice.operator(None,f,None,Settings())
    return calls


def test_operator_selects_each_drop(monkeypatch):
    assert commands(monkeypatch,["DROP"]) == []
    assert commands(monkeypatch,["HOLD"]) == ["arm","hold"]
    assert commands(monkeypatch,["HOLD","PASSIVE","DROP","RELEASE SUPPORTED"]) == [
        "arm","hold","compete","release"]
    assert commands(monkeypatch,["HOLD","DROP"],cancel=True) == [
        "arm","compete","hold","hold"]
    assert commands(monkeypatch,["HOLD","RANGE-FROZEN","RANGE","RANGE-COLD"]) == [
        "arm","range_frozen","range","range_cold","hold"]


def test_check_requires_current_monitor():
    data = {k:[dict(mode="auto",fast=False,stamp=1.)] for k in ("table","arm")}
    practice.check(data,1.15)
    with pytest.raises(ValueError):
        practice.check(data,1.25)
    data["arm"][-1]["fast"]=True
    with pytest.raises(ValueError):
        practice.check(data,1.15)


def test_visibility_distinguishes_frames_from_aligned_measurements():
    def row(t,ball=True):
        return dict(stamp=t,mode="auto",fast=False,ball=[1,2,3] if ball else None,blade=None)
    report = practice.visibility(dict(table=[row(.01),row(.06),row(.11),row(.16)],
                                      arm=[row(0),row(.05),row(.1),row(.15,False),row(.2)]))
    assert report["views"]["arm"]["fps"]==20
    assert report["views"]["arm"]["ball"]==4
    assert report["views"]["table"]["blade"]==0
    assert report["paired"]==2 and report["consecutive"]==1


def test_replay_rejects_future_marks():
    trial = practice.Replay.__new__(practice.Replay)
    trial.start,trial.readout = 0.,1.
    trial.frames_by_read = {1.05:[dict(stamp=1.04,stereo=True,point=[1,2,3])]}
    with pytest.raises(ValueError):
        list(trial.measure(1.05,np.zeros(5)))


def test_replay_reconstructs_aligned_marks(monkeypatch,tmp_path):
    class Body:
        sign = [1]*5

        def pose(self,q):
            return np.array([[0.,0.,0.,0.,0.,1.]])

    def build(*args):
        player = SimpleNamespace(arm=Body(),model=SimpleNamespace(n=0))
        bus = SimpleNamespace(player=player,limits=np.zeros((3,5)))
        return SimpleNamespace(motor=SimpleNamespace(__self__=bus),tick=0,stop=None),None
    monkeypatch.setattr(practice,"build",build)
    monkeypatch.setattr("scripts.bouncing.encounter.build",build)
    lens = dict(center=[320,240],rotation=np.eye(3).tolist(),origin=[0.,0.,-.3],focal=400.)
    radius = 8/np.sqrt(.5**2-.02**2)
    rows = [dict(start=i/30,sampled=i/30,before_write=i/30,ack=i/30,q=[0]*6,ref=[0]*6,
                 issued=[0]*6,request=[0]*5,late=False) for i in range(4)]
    record = dict(version=2,summary=dict(role="hold",demo=True),start=0.,exchanges=rows,
                  home=[0]*5,limits=[[-1,1]]*5,roll=0.,center=[0]*3,lenses=[lens,lens],
                  marks=[[None,[320,240,radius],None]],
                  samples=[dict(sampled=.1,stamp=.04,stereo=False,point=[0.,0.,.2])])
    path = tmp_path/"trial.json"
    path.write_text(json.dumps(record))
    model = SimpleNamespace(bank=SimpleNamespace(stride=np.ones(5)))
    check = practice.replay(model,path)
    assert check["verified_marks"]==1
    assert check["optical"]["candidates"]==0
    record["marks"][0][1][0] += 2
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match="reconstruction"):
        practice.replay(model,path)


def test_final_feedback_can_finish_a_command_but_never_issue_one(monkeypatch,tmp_path):
    events = []
    class History:
        def __init__(self,model,data):
            self.session = SimpleNamespace(last=None)
            self.drop = SimpleNamespace(role="compete",player=SimpleNamespace(model=model))
            self.stride = np.ones(5)
            self.active = self.fixed_onset = None
            self.verified_marks = 0
            self.frames_by_read,self.samples = {},[]
        def observe(self,tick,q,reference):
            self.last_feedback = dict(sampled=self.session.last)
            self.drop.player.model.n += 1
            events.append("observe")
        def choose(self,q,ref):
            events.append("choose")
            return np.zeros(5)
        def acknowledge(self,issued):
            events.append("ack")
    monkeypatch.setattr(practice,"Replay",History)
    row = dict(start=0.,sampled=.001,before_write=.002,ack=.003,late=False,q=[0]*6,
               ref=[0]*6,issued=[0]*6,request=[0]*5)
    data = dict(summary=dict(demo=True,updates=2),exchanges=[row],samples=[],
                terminal_feedback=dict(sampled=.034,q=[0]*5,ref=[0]*5))
    path = tmp_path/"final.json"
    path.write_text(json.dumps(data))
    stats = practice.replay(SimpleNamespace(n=0),path)
    assert stats["verified"] == 1 and stats["updates"] == 2 and stats["terminal_feedback"]
    assert events==["observe","choose","ack","observe"]
    data["terminal_feedback"]["ref"][1]=.01
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="final feedback"):
        practice.replay(SimpleNamespace(n=0),path)
