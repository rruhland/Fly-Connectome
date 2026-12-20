from types import SimpleNamespace
import numpy as np
from scripts.continual import shared_moments as memory,achieved_error as adaptive


def test_partial_observation_agrees_with_direct_fit():
    h = 4
    z = np.random.default_rng(646).normal(size=(200,8))
    y = z[:,0]+z[:,3]
    p = memory.projection(h)
    x = z@p.T
    np.testing.assert_allclose(x[:,0],z[:,0]+z[:,1]/h)
    np.testing.assert_array_equal(x[:,1:],z[:,[2,4,5,6,7]])
    g = np.tile(z.T@z,(45,1,1))
    rhs = np.tile(z.T@y,(45,1))
    bank = SimpleNamespace(prior=(None,g,rhs),stride=np.ones(5))
    controller = memory.Joint(bank,'frozen')
    np.testing.assert_allclose(controller.coefficient(h),np.linalg.lstsq(x,y,rcond=None)[0])


def test_joint_memory_reproduces_table_sufficient_statistics():
    rng = np.random.default_rng(645)
    q,u = rng.normal(0.,.01,(2,65,5))
    r = np.cumsum(np.vstack((np.zeros(5),u[:-1])),axis=0)
    g = np.tile(np.eye(8),(45,1,1))
    rhs = g[:,:,0].copy()
    stride = np.ones(5)
    bank = SimpleNamespace(prior=(None,g,rhs),stride=stride)
    a = memory.Joint(bank,'carry')
    for pos,ref,act in zip(q,r,u,strict=True):
        a.observe(pos,ref,True)
        a.record(act)
    s = memory.table.bridge.history(q,u,r,stride)
    m = memory.table.bridge.fit([(0,len(q),r,s,u)],stride)
    np.testing.assert_allclose(a.gram-g,m[:,:8,:8],atol=1.e-12)
    np.testing.assert_allclose(a.rhs-rhs,m[:,:8,8],atol=1.e-12)
    np.testing.assert_array_equal(g,np.tile(np.eye(8),(45,1,1)))


def test_error_updates_only_when_requested_effect_has_been_observed():
    m = adaptive.Memory('carry')
    values = np.ones((2,4,5))*.05
    a = adaptive.Controller(m,np.ones(5),np.zeros((45,8)),values,[3,6])
    for i in range(3):
        a(i,np.zeros(5),np.zeros(5))
    assert not m.n
    a(3,np.zeros(5),np.zeros(5))
    assert m.n==1 and a.change.min()>0.
    np.testing.assert_array_equal(values,np.full_like(values,.05))


def test_shuffle_changes_correspondence_only():
    x = np.eye(5,6)
    aligned,rotated = (adaptive.Memory(k) for k in ('carry','scrambled'))
    for m in aligned,rotated:
        m.write(x,np.zeros(5),np.array([.2,0.,0.,0.,0.]))
    np.testing.assert_allclose(np.roll(aligned.read(x),1),rotated.read(x))


def test_retention_cannot_average_away_one_low_continuation():
    from scripts.continual.interleaved_play_score import retention
    control = [2,2,1,1,4,2]
    assert retention(control,[control]*4)['passed']
    assert not retention(control,[control]*3+[[1]*6])['passed']
    assert not retention(control,[control]*3+[[0,4,4,4,4,4]])['passed']
