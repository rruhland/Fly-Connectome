import numpy as np

from scripts.experimental.tt405_physical_batch import Local, Reader, key


def test_local_value_is_shared_and_uses_only_paid_contrasts_with_support():
    x=np.zeros((8,11)); y=np.tile(np.array([0,1,0]),(8,1)); m=Local(dict(features=x,payoff=y))
    assert m.alpha(np.zeros(11))==.5
    assert m.alpha(np.full(11,20.))==0.
    assert Local(dict(features=x[:2],payoff=y[:2])).alpha(np.zeros(11))==0.
    assert Local().alpha(np.zeros(11))==0.


def test_official_initial_feed_does_not_rearm_direct_choice():
    r=Reader.__new__(Reader);r.active=True;r.far=False
    r.public_reward([1])
    assert r.active
    r.public_reward([-1,1])
    assert not r.active


def test_learned_features_are_public_optics_and_tracking_lag():
    x=np.zeros(6); q=np.zeros(6); ref=np.ones(6)
    k=key(x,q,ref)
    assert k.shape==(11,)
    assert np.allclose(k[:6],0.) and np.allclose(k[6:],.5/.23)
