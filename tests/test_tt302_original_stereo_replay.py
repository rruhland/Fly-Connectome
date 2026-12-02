import numpy as np
import pytest

pytest.importorskip('mujoco')
from scripts.experimental import tt302_original_stereo_replay as replay


def test_two_camera_selector_does_not_use_stale_or_clipped_sightings():
    assert replay.stereo_selected([None,None],None)==(None,None)
    assert replay.stereo_selected([None,{'clipped':True}],None)==(None,None)
    assert replay.stereo_selected([{'clipped':True},{'clipped':False}],None)==(None,None)


def episode(hit):
    intercept=np.array([.15,-1.33,1.11])
    t_hit=.44
    rows=[];enc=[]
    for t in range(6,60):
        enc.append([t,*np.zeros(6),*(intercept-np.array([0.,.026,0.]))])
        if t%2:
            continue
        age=t/60-t_hit
        vin=np.array([.25,-3.,.20])
        vout=np.array([-.82,-1.3,-1.65]) if hit and age>0 else vin
        a=np.array([0.,0.,-9.81])-.133*np.linalg.norm(vout)*vout
        p=intercept+age*vout+.5*age**2*a
        if -.95 < p[1] or p[2]<.70:
            continue
        rows.append([t,*p])
    return dict(gate=18,stereo=rows,encoders=enc)


def test_blind_decoder_accepts_negative_departure_as_a_contact():
    note=replay.compact_observer(episode(True))
    assert note['kind']=='observed_deflection'
    assert note['outbound'][1]<0.
    assert note['before_ticks'][-1]<note['after_ticks'][0]


def test_unbroken_trajectory_is_not_a_deflection():
    assert replay.compact_observer(episode(False))['kind']!='observed_deflection'
