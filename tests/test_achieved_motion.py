import numpy as np
from scripts.continual import achieved_motion as skill,achieved_score as table,achieved_drop_score as drop


def test_sequential_fit_equals_direct_relabeling():
    rng = np.random.default_rng(413)
    q,ref,u = rng.normal(size=(3,38,5))
    velocity = np.diff(q,axis=0,prepend=q[:1])
    policy = skill.Policy(np.ones(5))
    start = policy.gram.copy(),policy.target.copy()
    for i in range(len(q)):
        policy.observe(q[i],ref[i],True)
        policy.record(u[i])
    for h in (1,2,7,17,32):
        x = np.stack(((q[h:]-ref[:-h])/h,velocity[h:],q[:-h]-ref[:-h],velocity[:-h]),axis=-1).reshape(-1,4)
        np.testing.assert_allclose(policy.gram[h-1],start[0][h-1]+x.T@x,atol=1.e-11)
        np.testing.assert_allclose(policy.target[h-1],start[1][h-1]+x.T@u[:-h].ravel(),atol=1.e-11)
    count = policy.n
    assert count==5*sum(min(i,32) for i in range(38))
    policy.reset()
    policy.observe(q[0],ref[0],True)
    assert policy.n==count
    orig = policy.gram.copy()
    for i in range(1,38):
        policy.observe(q[i],ref[i],False)
        policy.record(u[i])
    np.testing.assert_array_equal(orig,policy.gram)
    assert policy.n==count


def test_cold_prior_and_one_causal_update():
    s = np.full(5,.1)
    p = skill.Policy(s)
    zero = np.zeros(5)
    p.observe(zero,zero,True)
    u = p.read(s,zero,2.)
    np.testing.assert_allclose(u,.5)
    p.record(u)
    assert p.n==0
    p.observe(.2*s,.5*s,True)
    assert p.n==5
    p.record(zero)
    p.observe(.5*s,.5*s,True)
    assert p.n==15 and p.read(s,zero,2.)[0]>.25
    assert np.max(abs(p.read(20*s,zero,-1.)))<=.8


def test_table_requires_both_halves():
    v = dict(cold=[0]*16,frozen=[1]*16,online=[3]*8+[1]*8)
    assert table.assess(v)==dict(acquired=True,continued=True,online=False)
    v['online'][-1] = 2
    assert table.assess(v)['online']


def test_drop_penalties():
    def result(f):
        return dict(flights=f,invalid=None,ticks=120,first=.010 if f else .20,rise=[.14]*f,nearest=[0,0,.004])
    rows = [{role:result(int(role!='cold')) for role in drop.ROLES} for _ in range(8)]
    d = drop.summarize(rows)
    assert d['transfer']['online'] and not d['continuing']
    assert d['stats']['cold']['rise_error']==.20
    rows[0]['online'].update(invalid='clearance',flights=0,first=.20)
    assert not drop.summarize(rows)['transfer']['online']
