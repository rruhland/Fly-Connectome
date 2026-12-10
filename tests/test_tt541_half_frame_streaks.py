from collections import Counter

import numpy as np
import pytest

from scripts.experimental import tt541_half_frame_streaks as G


def sensor(monkeypatch, bump):
    x=np.arange(6.)
    readout=(x,x,False,.0,None)
    monkeypatch.setattr(G.BASE,'step',lambda self,t,cam,q:readout)
    cam=object.__new__(G.LearnedCamera)
    cam.transition=type('Transition',(),dict(step=lambda self,t,x,age:bump(x)))()
    cam.transition_cpu_ns=0;cam.nonstock=[];cam.count=Counter()
    return cam,readout


def test_unchanged_readout_is_exact_stock_tuple(monkeypatch):
    cam,packet=sensor(monkeypatch,lambda x:x)
    assert cam.step(2,None,None) is packet
    assert cam.step(3,None,None) is packet
    assert not cam.nonstock


def test_adapter_changes_only_odd_effective_packet(monkeypatch):
    cam,packet=sensor(monkeypatch,lambda x:x+.1)
    b,x,*other=cam.step(3,None,None)
    assert b is packet[0] and np.array_equal(x,packet[0]+.1)
    assert other==[False,0.,None] and cam.nonstock==[3]
    with pytest.raises(ValueError,match='original exposure'):
        cam.step(2,None,None)
