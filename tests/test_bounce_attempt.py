from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.attempt import Attempt, EndTrial
from scripts.bouncing.feed import Frames, sample


def frame(t,x):
    return dict(stamp=t,ball=None if x is None else [x,9,12],mode="auto",
                fast=False,blade=[3,4],shape=None)


def test_staggered_cameras_once_and_no_extrapolation():
    frames = Frames(1.)
    data = dict(table=[frame(1.02,1),frame(1.07,2)],
                arm=[frame(1.,0),frame(1.05,10)])
    assert not list(frames.take(data,1.01))
    row, = list(frames.take(data,1.08))
    assert row[-1][1] == pytest.approx([4.,9.,12.])
    assert not list(frames.take(data,1.08))
    data["arm"].append(frame(1.10,None))
    row, = list(frames.take(data,1.12))
    assert row[-1][1] is None
    assert sample(data["arm"],1.05,("auto",False))[0]==10
    assert sample(data["arm"],1.05,("orange",False)) is None
    assert sample([frame(1,1),frame(1.12,2)],1.06,("auto",False)) is None


def test_release_needs_consecutive_centered_descending_pairs():
    t = Attempt.__new__(Attempt)
    t.center = np.zeros(3)
    t.session = SimpleNamespace(last=3.)
    t.prior = t.active = None
    for i,point in enumerate(([0,0,.2],[0,0,.2],[.2,0,.14],[0,0,.18],None,
                               [0,0,.14],[0,0,.16],[0,0,.14])):
        assert t.active is None
        t.release(1+i/20,None if point is None else np.array(point))
    assert t.active==3.


def test_missed_timing_cannot_resume():
    t = Attempt.__new__(Attempt)
    t.drop = SimpleNamespace(learner=SimpleNamespace(reset=lambda:None))
    t.reset()
    with pytest.raises(EndTrial):
        t.observe(0,np.zeros(5),np.zeros(5))
