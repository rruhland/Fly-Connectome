import numpy as np
from scripts.continual import reciprocal,repeat_gain,public_posture,mount_view
from scripts.continual.snapshot_replay import restore


def test_fit_ignores_common_velocity_and_rotation():
    with np.load('artifacts/cl166_impact_readout/observations.npz') as f:
        data = dict(f)
    base = reciprocal.fit(data)
    for k in ('incoming','target','velocity'):
        data[k] = data[k]+[.7,-.3,.2]
    for k in ('incoming','target','velocity','n'):
        data[k] = data[k][...,[2,0,1]]
    np.testing.assert_allclose(reciprocal.fit(data),base,atol=1.e-12)
    np.testing.assert_array_equal(restore().effect,base)


def test_no_position_request():
    p = restore()
    p.update((22.,np.zeros(2),np.array([.02,0.,-1.6])))
    prev = p.cue.copy()
    p.update((22.,np.ones(2),np.array([.02,0.,-1.6])))
    np.testing.assert_array_equal(p.cue,prev)
    assert p.rise is None


def test_credit_only_changes_next_interaction():
    src = restore()
    limits = np.stack((src.stride,src.lo,src.hi))
    p = repeat_gain.Player(src.arm,limits,src.model,src.effect,True,role='adapt')
    for t in (7,9,11):
        p.tick = t
        p.update((13.,np.zeros(2),np.array([0.,0.,-2.])))
    assert not p.writes
    p.tick = 21
    p.update((35.,np.zeros(2),np.array([0.,0.,-1.7])))
    assert len(p.writes)==1 and p.effect[0,0]<p.nominal
    np.testing.assert_array_equal(src.effect,restore().effect)


def test_camera_and_training_fallbacks():
    assert mount_view.silhouette(np.zeros((42,42,3),np.uint8)) is None
    bank = [{'trace':np.ones((1,6)),'bits':[False,True,True]}]
    predicted = public_posture.predict(bank,np.ones((2,6)))
    for role in public_posture.ROLES:
        assert predicted[role]==[[False,True,True]]*2
