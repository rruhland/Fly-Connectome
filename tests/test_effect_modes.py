import numpy as np
from scripts.continual import effect_modes as skill,velocity_authority as strength,velocity_lessons as outcome


def test_velocity_scale_keeps_achieved_position_when_tracking_error_changes():
    x = np.random.default_rng(656).normal(size=(5,4,5))
    for k in strength.GAINS:
        y = strength.scale(x,k)
        np.testing.assert_allclose(x[:,0]+x[:,1],y[:,0]+y[:,1])
        np.testing.assert_allclose(y[:,1:],k*x[:,1:])


def test_modes_preserve_within_cue_variability_only():
    rng = np.random.default_rng(658)
    x = rng.normal(size=(6,8,4,4,5))
    y = x+rng.normal(size=(6,1,4,4,5))
    a,p = skill.modes(x)
    b,q = skill.modes(y)
    np.testing.assert_allclose(a,b,atol=1e-11)
    np.testing.assert_allclose(p,q)
    assert 0<p.sum()<=1
    v = a.reshape(skill.K,-1)
    np.testing.assert_allclose(v@v.T,np.diag((v*v).sum(1)),atol=1.e-11)


def test_normalization_carries_exact_arrival_and_later_positions():
    x = np.random.default_rng(658).normal(size=(39,4,5))
    n = 23
    z = skill.normalize(x,n)
    ticks = np.array([0,n,n+2,n+15,n+16])
    y = skill.restore(z[None],ticks,n)[0]
    np.testing.assert_array_equal(y,x[[0,n,n+2,n+15,-1]])


def test_velocity_lessons_do_not_push_wins_or_small_errors():
    v = np.array([[.5,3.,1.],[.5,5.,1.],[.5,4.,1.],[.5,2.,1.],[.5,6.,1.]])
    a = outcome.lessons(np.zeros((5,7)),v,np.array([True,True,False,False,False]))
    np.testing.assert_array_equal(a[:3],0.)
    np.testing.assert_array_equal(a[3:],[[0.,1.,0.],[0.,-1.,0.]])


def test_online_rank_one_consequence_update_matches_regularized_joint_fit():
    from scripts.continual import mode_value as bandit
    rng = np.random.default_rng(659)
    keys = rng.normal(size=(14,7))
    design = bandit.Design(keys)
    x = np.stack([design(key) for key in keys])
    y = rng.integers(2,size=x.shape[:2]).astype(float)
    fresh = bandit.Regression(x[:9],y[:9])
    m = fresh.copy()
    for i in range(9,14):
        m.write(x[i,i%13],y[i,i%13])
    a = x[:9].reshape(-1,104)
    b = np.stack([x[i,i%13] for i in range(9,14)])
    c = np.array([y[i,i%13] for i in range(9,14)])
    penalty = np.diag(np.r_[np.ones(8),np.full(96,8.)])
    expected = np.linalg.solve((a.T@a+penalty)/13+b.T@b,a.T@(y[:9].ravel()-.5)/13+b.T@(c-.5))
    np.testing.assert_allclose(m.beta,expected,atol=1.e-12)
    assert fresh.n==0 and m.n==5


def test_one_outcome_only_and_first_choice_precedes_its_label():
    from scripts.continual import mode_value as bandit
    keys = np.random.default_rng(82).normal(size=(12,7))
    x = np.stack([bandit.Design(keys)(key) for key in keys])
    model = bandit.Regression(x[:0],np.empty((0,13)))
    log = []
    def reveal(j,k):
        assert j==len(log)
        log.append(k)
        return j%2==0
    _,trace = bandit.stream(model,x,np.arange(12)//3,reveal,'reset')
    assert len(log)==12 and [t[1] for t in trace]==list(range(3))*4
    assert log[::3]==[0]*4
    assert model.n==0


def test_inverse_gap_policy_normalizes_and_explores_weak_actions_less():
    from scripts.continual import mode_value as bandit
    p = bandit.probabilities(np.array([.6,.1,.7,.9]),4)
    np.testing.assert_allclose(p.sum(),1.)
    assert 0<p[1]<p[0]<p[2]<p[3]
    np.testing.assert_allclose(bandit.probabilities(np.ones(3),1),1./3)


def test_rally_credit_changes_only_weak_failures_and_masks_absence():
    from scripts.continual import departure_credit as d
    assert d.teach(0.,6.,None,False) is None
    assert d.teach(.25,6.,4.,True)==.25
    assert d.teach(.25,6.,6.1,False)==.25
    assert d.teach(.25,6.,5.5,False)==.75
    assert d.teach(.25,6.,4.,False)==1.
    m = d.Memory()
    key = np.zeros(7)
    m.write(key,None)
    assert m.read(key)==0. and not m.keys
    m.write(key,.75)
    key[0] = 1.
    assert m.read(key)<.001 and m.read(np.zeros(7))==.375
