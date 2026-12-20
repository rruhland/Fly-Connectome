import numpy as np
from scripts.continual import reply_history as history,vision_deadline as vision
from scripts.continual import start_authority as start,physical_time as physical,evidence_games as evidence


def test_first_inbound_observation_stays_in_prefix():
    obs = [(False,None)]*start.H+[(False,[0]*4+[-2])]
    assert start.first({'obs':obs},0)==start.H
    obs[3] = obs[-1]
    assert start.first({'obs':obs},0)==3


def test_release_clamps_to_available_interval():
    assert vision.release('pair',9,10,4)==10
    assert vision.release('before',6,10,4)==4
    assert vision.release('preview',8,10,4)==4
    assert vision.release('contact',7,10,4)==7


def test_projected_side_can_cross():
    assert history.ray([-.4,1.,1.,1.,-4.,0.])>0
    assert history.ray([.4,1.,1.,-1.,-4.,0.])<0


def test_credit_features_are_causal_and_separate_point_history():
    packet = [0,1,2,3,4,5]
    obs = [(False,packet)]*4+[(True,packet)]
    a = history.encode([packet],obs,4)
    b = history.encode([packet],obs+[(False,None)],4)
    for x,y in zip(a,b,strict=True):
        np.testing.assert_array_equal(x,y)
    assert a[-1]==(True,False)
    assert a[0][-1]==0
    assert history.vote([],{},'cold')==[.10,.50]


def test_ordinary_and_low_vote_use_past_only():
    r = dict(incoming=np.zeros(2),outgoing=np.ones(3))
    bank = [dict(r,target=[True,False])]*3
    a = history.vote(bank,dict(r,target=[False,True]),'online')
    b = history.vote(bank,dict(r,target=[True,False]),'online')
    assert a==b and a[0]>.5 and a[1]<.5


def test_rising_packet_cannot_revise_after_deadline():
    rise = evidence.optical.Rise()
    rise.n = 4
    assert evidence.change(rise,[0,0,1,0,-2,1],np.array([0,1,1]),60) is None


def test_warp_keeps_last_twelve_cycles_at_native_rate():
    d = np.array([24,30,38])
    x = np.stack([physical.map_tick(d,30,t,12) for t in range(32)])
    np.testing.assert_array_equal(x[0],0)
    np.testing.assert_array_equal(x[30],d)
    np.testing.assert_array_equal(np.diff(x[18:],axis=0),1)
    np.testing.assert_allclose(x[:,1],np.arange(32))
    assert np.all(np.diff(x,axis=0)>0)
