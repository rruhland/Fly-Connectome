from types import SimpleNamespace
from unittest.mock import patch
import math
import numpy as np
import pytest
from scripts.continual import rebound_practice107 as motion
from scripts.continual import rebound_practice107_bank as bank
from scripts.continual import rebound_practice107_panel as app
from scripts.continual import rebound_practice107_train as train
from scripts.continual import rebound_practice107_hand as hand


def test_requires_approach_then_optical_rise():
    cue=motion.Turn()
    assert not cue.read(.02,.07,.8,.033)
    assert not cue.read(.06,.04,-1.4,.04)
    assert cue.read(.09,.07,1.,.03)
    assert not cue.read(.09,.07,1.,.03)
    assert not cue.read(.4,.07,1.,.03)


def test_weak_rise_and_high_turn_stay_inert():
    cue=motion.Turn()
    assert not cue.read(0.,.14,-1.,.033)
    assert not cue.read(.033,.16,.6,.033)
    assert not cue.read(.07,.06,.01,.033)
    assert not cue.read(.10,.08,math.inf,.03)
    assert not cue.read(.14,.08,1.,.12)


def test_no_missing_optical_cause():
    rows=np.zeros((14,26))
    rows[-1,0]=1.
    with pytest.raises(AssertionError):
        train.observe(rows)
    rows[-2:,1]=1.
    rows[-2:,2:4]=[[.04,-1.],[.065,.7]]
    rows[-2:,7]=[.032,.066]
    assert train.observe(rows)
    rows[-1,0]=0.
    with pytest.raises(AssertionError):
        train.observe(rows)


def test_training_assembly_unique():
    assert bank.replace("abc","b","d")=="adc"
    with pytest.raises(RuntimeError):
        bank.replace("abc","d","z")
    with pytest.raises(RuntimeError):
        bank.replace("aba","a","x")


def test_persistent_controls_and_negative():
    with patch.object(app.play.live.prior,"player",return_value=SimpleNamespace(save=lambda: [])):
        skill=app.Skill(np.ones(48),"fixed")
        assert skill.filter.mode=="frozen"
        assert skill.save()==([], [0.]*10)
        assert all(z==0. for z in app.Skill(np.ones(48),"prior").filter.w)
        with pytest.raises(ValueError):
            app.Skill(np.ones(48),"unknown")


def test_dip_keeps_fingers_attached():
    model=hand.images.Hand([0.,0.,.5],3,"copy")
    f=SimpleNamespace(ball=None)
    scene=hand.challenge(.135)
    before,tips=scene(model,.0,f)
    center,tips2=scene(model,.30,f)
    after,_=scene(model,.60,f)
    np.testing.assert_allclose(before,after)
    assert np.linalg.norm(center-before)==pytest.approx(.135)
    for old,new in zip(tips,tips2,strict=True):
        np.testing.assert_allclose(old[0]-before,new[0]-center)
