import numpy as np
from scripts.continual import recall_credit as credit,recall_credit_score as score


def test_grouped_values_exclude_every_leg_in_launch():
    ids = np.array([[3,1],[3,2],[1,3]])
    eff = np.array([[1,0],[0,1],[-1,1]])
    launch = np.array([0,0,1])
    got = score.utility(ids,launch,eff)
    np.testing.assert_allclose(got,[[.5,-.5],[.5,0],[0,.25]])
    np.testing.assert_array_equal(score.pick(got),[1,1,2])
    np.testing.assert_array_equal(score.pick(np.zeros_like(got)),0)
    eff[:2] = -1
    np.testing.assert_allclose(score.utility(ids,launch,eff)[:2],got[:2])


def test_rank_depends_only_on_initial_query_and_achieved_movement():
    rng = np.random.default_rng(614)
    keys = rng.normal(size=(40,7))
    keys[:,2] = rng.uniform(.3,.6,len(keys))
    train = keys,rng.uniform(-.8,.8,(len(keys),46,5))
    q = keys[10].copy()
    ids,strength = credit.candidates(train,q)
    assert len(set(ids))==8 and np.all(np.diff(strength)<=0)
    original = credit.motor.recall(*train,q,'small')
    revision = dict(length=4,gain=1.,weight=.6,delta=[0.,.01,0.,0.,0.,0.])
    for i,s in zip(ids,strength):
        tape = credit.issue(train,q,dict(length=5),i)
        assert np.isclose(np.linalg.norm(np.cumsum((tape-original)[:round(q[2]*60)],0)),s)
        revised = credit.issue(train,q,revision,i)
        np.testing.assert_array_equal(tape[:4],revised[:4])


def test_retiming_preserves_prefix_and_translates_constant_rates():
    from scripts.continual import swing_sync as swing
    u = np.full((46,5),.2)
    for d in swing.DELAYS:
        v = swing.shift(u,14,d)
        np.testing.assert_array_equal(u[:14],v[:14])
        np.testing.assert_allclose(v[:26].sum(0),.2*(26-d))
        np.testing.assert_allclose(v[26:38],.2)
        assert np.abs(swing.shift(u*4,14,d)).max()<=.8


def test_paired_retiming_respects_the_direction_of_credit():
    from scripts.continual import swing_sync_score as model
    x = np.ones((32,1))
    y = np.tile([0,0,0,1,1],(32,1))
    for a,b in [(y,1),(y[:,[0,4,3,2,1]],-1),(y*0,0)]:
        direction = model.DELAYS[model.choose(x,a,x[:1])[0]]
        assert np.sign(direction)==b


def test_repair_alignment_keeps_received_prefix_and_displacement():
    from scripts.continual import repair_map as m
    d = np.zeros((46,5))
    d[1:24] = .03
    for ticks in (-5,0,5):
        out = m.align(d,25,25+ticks)
        np.testing.assert_array_equal(out[:m.K],0.)
        np.testing.assert_allclose(out.sum(0),d.sum(0))


def test_opposite_geometry_reverses_the_motor_change():
    from scripts.continual import repair_map as m
    jac = np.eye(6,5)
    x = np.ones((46,6))
    a = m.remap(jac,x)
    np.testing.assert_allclose(m.remap(-jac,x),-a)
    np.testing.assert_allclose(a,1/(1+.04**2))
    repaired = np.array([[1.],[2.],[3.],[5.]])
    wins = np.zeros((2,1))
    i,w = m.neighbors(np.array([0.]),wins,repaired)
    assert w.sum()<.01
    i,w = m.neighbors(np.array([2.]),wins,repaired)
    assert i[0]==1 and w[0]>.99
