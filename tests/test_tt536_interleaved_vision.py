from types import SimpleNamespace
import numpy as np
import pytest

from scripts.experimental import tt536_interleaved_vision as study


def fake(monkeypatch, *, bad_period=False, stale=False, mismatch=False):
    def vision(rig,dt,raw=True):
        return SimpleNamespace(rig=rig,dt=dt,seen=[],eye=None)
    def optics(_,checkpoint):
        return SimpleNamespace(filter=SimpleNamespace(period=study.CAM_PERIOD*(2 if bad_period else 1)),latest=None)
    def lookup(track,t,frames,q):
        track.seen.append((t,frames is not None))
        if frames is not None:
            tau=t/60. if not stale or t%2==0 else (t-1)/60
            value=t%2+1 if not mismatch else 4*t%2+1+int(t%2)*300
            track.eye.latest=SimpleNamespace(time=tau,x=np.array([.001*value,-1.,1.,0.,-3.,0.]))
        return None if track.eye.latest is None else track.eye.latest.x
    monkeypatch.setattr(study.MP,'Vision',vision)
    monkeypatch.setattr(study.MP,'LearnedOptics',optics)
    monkeypatch.setattr(study.MP,'observed',lookup)
    return SimpleNamespace(capture=lambda:{'left':np.zeros((2,2,3),np.uint8),'right':np.zeros((2,2,3),np.uint8)})


def test_even_never_observes_odd_and_odd_uses_its_real_clock(monkeypatch):
    c=fake(monkeypatch);s=study.Interleaved({'same':['known lens']},1/60,True)
    q=np.zeros(6)
    x=[s.step(t,c,q) for t in range(5)]
    assert s.base.rig is not s.odd.rig
    assert s.base.seen==[(0,True),(1,False),(2,True),(3,False),(4,True)]
    assert s.odd.seen==[(1,True),(3,True)]
    for t in range(5):
        a,b,on,_,_=x[t]
        assert on==bool(t%2)
        assert (a[0]!=b[0])==bool(t%2)
    assert s.count['rendered_0']==3 and s.count['rendered_1']==2


def test_stale_or_grossly_disagreeing_odd_sample_falls_back(monkeypatch):
    q=np.zeros(6)
    for args in ({'stale':True},{'mismatch':True}):
        c=fake(monkeypatch,**args);s=study.Interleaved({},1/60,True)
        s.step(0,c,q)
        original,trial,on,_,_=s.step(1,c,q)
        assert not on and trial is original


def test_disabled_has_no_additional_image_and_incorrect_period_fails(monkeypatch):
    c=fake(monkeypatch);s=study.Interleaved({},1/60,False)
    q=np.zeros(6)
    for t in range(4):
        a,b,on,_,_=s.step(t,c,q)
        assert a is b and not on
    assert not s.count['rendered_1'] and s.odd is None
    fake(monkeypatch,bad_period=True)
    with pytest.raises(ValueError):study.Interleaved({},1/60,True)
