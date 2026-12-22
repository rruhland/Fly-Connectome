from dataclasses import dataclass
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


def test_check_requires_current_monitor():
    data = {k:[dict(mode="auto",fast=False,stamp=1.)] for k in ("table","arm")}
    practice.check(data,1.15)
    with pytest.raises(ValueError):
        practice.check(data,1.25)
    data["arm"][-1]["fast"]=True
    with pytest.raises(ValueError):
        practice.check(data,1.15)


def test_replay_rejects_future_marks():
    trial = practice.Replay.__new__(practice.Replay)
    trial.start,trial.readout = 0.,1.
    trial.frames_by_read = {1.05:[dict(stamp=1.04,stereo=True,point=[1,2,3])]}
    with pytest.raises(ValueError):
        list(trial.measure(1.05,np.zeros(5)))
