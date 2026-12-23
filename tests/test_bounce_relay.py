"""Exercise post-release optical estimates without a camera or motor connection."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_relay import Relay
from scripts.bouncing.relay_archive import masked


CENTER = np.array([.10,.20,.30])
FACE = (380.,380.)


def setup_relay(mode="fit"):
    clock = Relay(mode)
    track = SimpleNamespace(rest=(.8,380.,154.,20.,380.,(320.,100.,25.)),
                            radius=20.,blade=[380.,380.,76.],released=True)
    return clock,track


def test_wrist_does_not_start_or_supply_a_table_measurement():
    clock,track = setup_relay()
    track.released = False
    clock.capture(1.,CENTER+[0.,0.,.2])
    clock.observe(track,CENTER,1.05,None,FACE,[320.,160.,25.],1.05)
    assert clock.read(1.1,True) is None and clock.anchor is None
    track.released = True
    clock.observe(track,CENTER,1.05,None,FACE,[320.,160.,25.],1.05)
    assert clock.read(1.1,False) is None
    np.testing.assert_allclose(clock.read(1.08,True),CENTER+[0.,0.,.2])
    np.testing.assert_allclose(clock.read(1.1,True),CENTER+[0.,0.,.152])
    assert clock.last==1. and len(clock.samples)==1 and len(clock.used)==1
    assert clock.read(1.12,True) is None


def test_learns_ratio_only_from_new_close_pairs_and_returns_to_table():
    clock,track = setup_relay()
    point = CENTER+[0.,0.,.10]
    clock.capture(1.,point)
    clock.observe(track,CENTER,1.,point,FACE,[320.,200.,25.],.998)
    assert clock.pairs==1
    clock.observe(track,CENTER,1.03,point,FACE,[320.,200.,25.],.998)
    clock.observe(track,CENTER,1.06,point,FACE,[320.,200.,25.],1.03)
    assert clock.pairs==1
    clock.observe(track,CENTER,1.09,None,(380.,370.),[320.,225.,25.],1.085)
    # One paired observation with 100 mm table motion for 80 mm wrist
    # travel gives a 1.2 slope with the initial 40 mm prior.
    np.testing.assert_allclose(clock.read(1.1,True),CENTER+[0.,0.,.09])
    clock.observe(track,CENTER,1.14,point,FACE,None,None)
    clock.capture(1.14,point)
    np.testing.assert_allclose(clock.read(1.15,True),point)
    assert clock.pending is None and len(clock.used)==1


@pytest.mark.parametrize("blade,mark,stamp",[
    (None,[320,170,25],1.07),(FACE,None,None),(FACE,[390,150,25],1.07),
    (FACE,[320,170,12],1.07),(FACE,[320,170,25],1.0),
    (FACE,[320,170,25],1.15),(FACE,[320,np.nan,25],1.07)])
def test_reject_missing_inconsistent_or_out_of_order(blade,mark,stamp):
    clock,track = setup_relay()
    clock.capture(1.,CENTER+[0.,0.,.1])
    clock.observe(track,CENTER,1.08,None,blade,mark,stamp)
    assert clock.pending is None and clock.read(1.13,True) is None


def test_repeated_wrist_sightings_do_not_extend_table_horizon():
    clock,track = setup_relay()
    clock.capture(1.,CENTER+[0.,0.,.1])
    for t in (1.05,1.1,1.15):
        clock.observe(track,CENTER,t,None,FACE,[320.,200.,25.],t)
    assert clock.read(1.17,True) is not None
    assert clock.read(1.18,True) is None
    assert len(clock.samples)==1 and not clock.pairs


def test_masked_pair_is_scored_before_training_on_its_target():
    rows = [(1.,FACE,[380,154,20],1.,[320,100,25]),
            (1.05,FACE,[380,254,20],1.05,[320,200,25])]
    n,errors = masked(rows)
    assert n==1
    np.testing.assert_allclose(errors,[[20.,20.,100.]])
