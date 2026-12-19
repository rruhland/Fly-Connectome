import numpy as np
from scripts.continual import follow_motion as job, follow_games as active


def test_online_updates_recover_batch_moments_on_issued_commands():
    rng = np.random.default_rng(640)
    stride = np.repeat(.08,5)
    q = rng.normal(0.,.01,(17,5))
    reg = np.diag([2.,8.,8.,8.,16.,16.,32.,32.])
    gram = np.tile(reg,(45,1,1))
    rhs = gram[:,:,0].copy()
    prior = active.solve(gram,rhs),gram,rhs
    ticks = np.array([3,6,10,13,17])
    code = rng.normal(0.,.2,(len(ticks),4,5))
    actor = job.Update(stride,prior,code,ticks,False)
    r = [np.zeros(5)]
    u = []
    for j,z in enumerate(q):
        u.append(actor(j,z,r[-1]))
        r.append(r[-1]+stride*u[-1])
        n = ticks[ticks>j][0]-j
        np.testing.assert_allclose(actor.coef[n-1],np.linalg.solve(actor.gram[n-1],actor.rhs[n-1]))
    r,u = np.array(r[:-1]),np.stack(u)
    x = job.bridge.history(q,u,r,stride)
    batch = job.bridge.fit([(0,len(q),r,x,u)],stride)
    np.testing.assert_allclose(actor.gram-gram,batch[:,:-1,:-1],atol=1.e-13)
    np.testing.assert_allclose(actor.rhs-rhs,batch[:,:-1,-1],atol=1.e-13)
    assert np.all(gram==reg)


def test_past_episodes_change_the_next_initial_command_and_reset_is_exact():
    gram = np.tile(np.eye(8),(45,1,1))
    rhs = np.zeros((45,8))
    coeff = active.solve(gram,rhs)
    target = np.ones((1,4,5))
    stride = np.ones(5)
    a = job.Update(stride,(coeff,gram,rhs),target,np.array([3]),False)
    z = np.zeros(5)
    assert not a(0,z,z).any()
    b = job.Update(stride,(coeff,gram,rhs),target,np.array([3]),False)
    b.rhs[2,0] = .6
    c = job.Update(stride,(active.solve(b.gram,b.rhs),b.gram,b.rhs),target,np.array([3]),False)
    np.testing.assert_allclose(c(0,z,z),.2)
    assert not rhs.any()
