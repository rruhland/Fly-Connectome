import numpy as np
import pytest

from scripts.experimental import tt353_first_rise as t
from scripts.experimental.tt29_vision import Flight


def test_two_photos_recovers_gravity_and_drag_corrected_endpoint_rate():
    f=Flight(np.array([.13,-.82,.81]),np.array([.23,-3.6,2.18]),.32,.51,0,0,3,True)
    before,_=f.advance(.34)
    after,v=f.advance(.34+t.PHOTO)
    assert t.two_photos(before,after,t.PHOTO,f.damping)==pytest.approx(v[2],abs=1e-13)


def test_fusion_needs_previous_descending_sequence_and_new_observed_height():
    m=t._read(t.MODEL)
    toward=Flight(np.array([.18,-.82,m['height']]),np.array([.22,-3.6,-2.5]),1.,.52,0,0,4,False)
    away=Flight(toward.position,np.array([.22,-3.6,2.3]),1.,.52,0,0,1,True)
    k=1.+.020
    frames=[(k-j*t.PHOTO,toward.advance(k-j*t.PHOTO)[0]) for j in (3,2,1)]
    z0=away.advance(k)[0];z1=z0+np.array([0.,0.,.009])
    e0=t.bounce(frames,k,z0,m);e1=t.bounce(frames,k,z1,m)
    assert e0 is not None and e1 is not None
    assert e0['reflected_vz']==e1['reflected_vz']
    assert e0['first_height_vz']<e1['first_height_vz']
    assert e0['pre_clock_s']<e0['bounce_s']<k
    assert 0.<e0['first_photo_fraction']<1.
    assert t.bounce(frames,k,toward.advance(k)[0],m) is None
    assert t.bounce(frames[1:],k,z0,m) is None


def test_current_velocity_only_preserves_native_eligibility_fields():
    f=Flight(np.array([.13,-.82,.81]),np.array([.23,-3.6,2.18]),.32,.51,1.2,.14,3,False)
    g=t.amended(f,dict(clock_s=.32,first_height_vz=1.92))
    assert g is not f and g.bounced==f.bounced and g.depth_sigma==f.depth_sigma and g.rms==f.rms
    np.testing.assert_array_equal(g.position,f.position)
    np.testing.assert_array_equal(g.velocity,[.23,-3.6,1.92])
    assert t.amended(f,dict(clock_s=.35,first_height_vz=1.92)) is f


def test_held_denominators_and_stop_decision():
    d=t._read(t.RESULT)
    p=t._read(t.PLAN)
    assert {v['id'] for v in p['train']}.isdisjoint(v['id'] for v in p['held'])
    assert d['protocol']==t._hash(t.PLAN) and d['material']==t._hash(t.MODEL)
    assert len(d['offers'])==69 and not d['qualification']
    measured=d['summary']['first']['2']['all']
    assert measured['episodes']==64 and measured['releases']==8
    assert measured['wins_over_stock']=={'first_height':4,'reflected':6}
    assert all(r['native_leg'] is not None for r in d['causal_detections'])
    assert sum(r['first_fresh_tick']==r['first_detected'] for r in d['offers'])==56
    assert all(r['horizon'] in (2,4) for r in d['next_optical_forecasts'])
