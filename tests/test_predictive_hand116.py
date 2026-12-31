import numpy as np
import pytest

from scripts.continual import predictive_hand116 as hand


def skill(mode):
    rng=np.random.default_rng(73)
    return hand.Skill(rng.normal(size=48),mode,np.zeros(48),rng.normal(size=(3,15)))


def sense(a,stamps):
    drive=a.start()
    v=np.array([3.,7.,-1.])
    return np.stack([drive.forecast(t,np.sin(i*.94)*v,v*i*.35) for i,t in enumerate(stamps)])


def test_carry_delayed_receipts_control_the_next_prediction():
    a=skill("carry")
    t=np.arange(13)/30.
    x=sense(a,t)
    old=a.book.w.copy()
    assert a.book.n==11
    y=sense(a,t)
    assert not np.allclose(x,y) and not np.allclose(old,a.book.w) and a.book.n==22


def test_freezing_does_not_freeze_encoder_input():
    a=skill("frozen")
    x=sense(a,np.arange(18)/30.)
    assert not a.book.n and x.std()>0.
    np.testing.assert_array_equal(a.book.w,a.table.w)


def test_prior_and_deliberately_wrong_association():
    t=np.arange(13)/30.
    x,y,z=[sense(skill(m),t) for m in ("carry","reverse","frozen")]
    np.testing.assert_allclose(x+y,2*z,atol=1.e-12)
    np.testing.assert_array_equal(x[:3],z[:3])
    assert not np.allclose(x,z)


def test_reset_and_replay():
    a=skill("reset")
    t=np.arange(10)/30.
    x=sense(a,t)
    np.testing.assert_array_equal(x,sense(a,t))
    np.testing.assert_array_equal(x,sense(skill("carry"),t))


def test_elapsed_time_causality():
    a=skill("carry")
    sense(a,[0.,.051,.095,.125])
    assert a.book.n==1
    with pytest.raises(ValueError):
        sense(a,[0.,.020,.018])


def test_cold_and_corrupt():
    a=skill("cold")
    assert not a.book.w.any()
    assert sense(a,np.arange(12)/30.).std()>0.
    with pytest.raises(ValueError):
        hand.Skill([np.inf]*48,"cold",np.zeros(48),np.zeros((3,15)))
    with pytest.raises(ValueError):
        skill("unknown")
