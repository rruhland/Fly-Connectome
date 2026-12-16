import numpy as np
from scripts.continual import native_access as native,native_access_score as access
from scripts.continual import speed_envelope as speed,speed_envelope_score as audit


def test_native_saved_proposals_and_outcomes():
    assert access.report()==native._read(native.ROOT/'results.json')


def test_nested_velocity_screens():
    d = audit.report()
    assert not d['violations']
    assert d==speed._read(speed.ROOT/'results.json')


def test_rate_envelope_position_and_travel():
    rng = np.random.default_rng(11)
    limits = np.tile([.1,-1.,1.],(5,1)).T
    for _ in range(50):
        q = rng.uniform(-1,1,5)
        axis = rng.normal(size=5)
        origin = np.clip(q+rng.uniform(-.5,.5,5),-1.,1.)
        top,v,excess = speed.capacity(q,10.,axis,limits,origin,True)
        assert np.max(abs(v))<=.080001
        assert np.max(abs(q-3*v))<=1.000001 and np.max(abs(q+v))<=1.000001
        np.testing.assert_allclose(excess,np.maximum(0.,abs(q-3*v-origin)-.225),atol=1.e-12)
        assert np.isclose(top,60*(axis@v))
        assert top<=speed.capacity(q,10.,axis,limits,None,True)[0]+1.e-10


def test_limit_direction_and_approach_room():
    limits = np.tile([.1,-1.,1.],(5,1)).T
    for sign in (-1,1):
        axis = sign*np.ones(5)
        for q in (-axis,axis):
            assert speed.capacity(q,12.,axis,limits,None,True)[0]==0.
            assert speed.capacity(q,12.,axis,limits,None,False)[0]>0.
