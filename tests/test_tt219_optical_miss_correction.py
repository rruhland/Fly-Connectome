import numpy as np

from scripts.experimental import tt219_optical_miss_correction as m
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_only_camera_path_detects_the_signed_net_deficit():
    out=np.linspace(-1.70,-.04,23)
    y=np.r_[np.linspace(-1.32,-1.70,6,endpoint=False),out]
    z=np.r_[np.linspace(1.04,.91,6), .757-.9*out-.45*out*out]
    track=np.c_[np.arange(len(y))/30., .24+.14*y,y,z]
    probe=m.optical(track)
    assert probe is not None and abs(probe['z_net_m']-.757)<1.e-6
    assert probe['clearance_to_ball_center_m']<-.15
    assert m.optical(track[:9]) is None


def test_unchanged_grip_and_equal_motion_budget():
    x=np.zeros((51,6));x[:,5]=.055
    stride=np.full(6,.08)
    assert np.array_equal(x,m.actions(x,np.zeros(6),40,stride))
    y=m.actions(x,np.ones(6),40,stride)
    assert np.array_equal(x[:,5],y[:,5]) and max(abs(y[:,:5].flatten()))<.8
    assert np.array_equal(x[:18],y[:18])
    assert m.BUDGET==13+2*8


def test_matched_optimizer_without_direction_cannot_read_camera_grade():
    x=np.eye(6)
    e=[dict(theta=np.zeros(6),credit=(False,dict(miss_loss=.3))),
       dict(theta=x[0],credit=(False,dict(miss_loss=.12))),
       dict(theta=x[1],credit=(False,None))]
    pref=[.5,.1,.01]
    _,ds,os=m.choose(e,pref,x[2],direction=True)
    _,df,ob=m.choose(e,pref,x[2],direction=False)
    assert os==1 and ob==0
    assert not np.array_equal(ds,x[2]) and np.array_equal(df,x[2])


def test_receipts_show_directional_acquisition_but_only_one_rim_net_cord_mechanism():
    a,d=_read(m.CHECK),_read(m.TRIALS)
    s=_read(m.ROOT/'summary.json')
    assert _hash(m.PLAN)==d['protocol']==s['protocol_sha256']
    assert _hash(m.TRIALS)==s['trials_sha256']
    assert _hash(m.CHECK)==d['camera_anchor']==s['camera_anchor_sha256']
    assert a['gate'] and len(a['anchor']['actual']['raw_net_constraints'])==1
    assert a['anchor']['actual']['event_sha256']==_read(m.PLAN)['anchor']
    assert a['anchor']['credit'][1]['clearance_to_ball_center_m']<-.18
    good,blind=(d['trials'][k] for k in ('optical-direction','direction-blind'))
    assert len(good)==len(blind)==m.BUDGET and good[:13]==blind[:13]
    assert not any(v['actual']['landed'] for v in blind)
    passed=[i for i,v in enumerate(good) if v['actual']['landed'] and v['actual']['powered_answer']]
    assert passed==[13,21,24,26,28]
    assert all(good[i]['actual']['actual']['radius']>.07 for i in passed)
    assert all(good[i]['actual']['raw_net_constraints'] for i in passed)
    assert s['action_separation_gate'] and not s['interior_gate'] and not s['transfer']
    q=np.array([good[i]['actual']['actual']['location'] for i in passed])
    assert max(np.ptp(q,axis=0))<.00013
    assert all(v['actual']['same_receive_line'] and not v['actual']['clearance']['penetration_samples']
               for v in good+blind)
