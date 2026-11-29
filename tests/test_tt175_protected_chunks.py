import numpy as np

from scripts.experimental import tt175_protected_chunks as t


def test_bounded_program_carries_own_objective_without_free_joint_or_gripper():
    q=np.array([.151,-.67,0.,.8,-.11,.12]);lo=-np.ones_like(q); hi=-lo
    stride=np.full_like(q,t.motion.STRIDE)
    latent=np.array([2.,-1.,2.,-5.,.8]*6)
    goals=t.program(latent,13,q,lo,hi)
    actual=t.attained_targets(goals,q,(stride,lo,hi))
    assert len(goals)==t.MP.HORIZON
    assert np.array_equal(actual[:,5],np.full(len(goals),q[5]))
    assert np.max(abs(np.diff(np.vstack([q,actual]),axis=0)))<=.8*t.motion.STRIDE+1.e-12
    assert np.all(abs(actual)<=1.)
    assert np.allclose(actual[-1],actual[12])


def test_novelty_measures_attainable_targets_rather_than_arbitrary_requested_goals():
    q=np.zeros(6);lim=np.ones_like(q);stride=np.full_like(q,t.motion.STRIDE)
    goals=np.ones((5,6))*1000
    assert t.distinct(goals,[goals/2],q,(stride,-lim,lim),5)==0.
    assert t.distinct(goals,[-goals],q,(stride,-lim,lim),5)>.3


def test_composition_is_reward_blind_but_nearest_uses_paid_memory():
    rng=np.random.default_rng(402)
    x=rng.normal(size=(84,17)); y=rng.normal(size=(84,30)); p=np.arange(84)%3==0
    f=np.zeros(17)
    left=t.motion.Library(x,y,p); right=t.motion.Library(x,y,~p)
    assert np.array_equal(left.propose(f,'blind')[0],right.propose(f,'blind')[0])
    assert not np.array_equal(left.propose(f,'nearest')[0],right.propose(f,'nearest')[0])
