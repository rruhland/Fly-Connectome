from types import SimpleNamespace
import numpy as np
from scripts.continual import donor_precision as exchange, conditional_return as retained
from scripts.continual import second_encounter as second, moving_archive as transfer


def memory(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(12,8,14))
    g = x@x.transpose(0,2,1)+np.eye(8)
    b = rng.normal(size=(12,8))
    return SimpleNamespace(prior=(None,g,b))


def test_donor_changes_projected_precision_without_changing_motor():
    a,b = memory(691),memory(693)
    old,coef = exchange.factors(a)
    target,_ = exchange.factors(b)
    g,c = exchange.factors(exchange.transplant(a,b))
    np.testing.assert_allclose(g,target)
    np.testing.assert_allclose(c,coef)
    assert not np.allclose(old,g)
    assert not np.allclose(exchange.factors(b)[1],coef)


def test_trace_ablation_preserves_scale_and_original_shape():
    a,b = memory(14),memory(18)
    g,c = exchange.factors(exchange.transplant(a,b,True))
    old,coef = exchange.factors(a)
    target,_ = exchange.factors(b)
    total = lambda v:np.trace(v,axis1=1,axis2=2)
    normalize = lambda v:v/total(v)[:,None,None]
    np.testing.assert_allclose(total(g),total(target))
    np.testing.assert_allclose(normalize(g),normalize(old))
    np.testing.assert_allclose(c,coef)


def test_conditional_and_minimum_keep_drop_projection():
    a,b = memory(2),memory(4)
    _,g,r = a.prior
    _,dg,dr = b.prior
    raw = SimpleNamespace(prior=(None,g+dg,r+dr))
    changed = []
    for mode in (True,False):
        update = retained.complete(g,r,g+dg,r+dr,mode)
        h,v = exchange.factors(SimpleNamespace(prior=(None,*update)))
        z,c = exchange.factors(raw)
        np.testing.assert_allclose(h,z)
        np.testing.assert_allclose(v,c)
        assert np.linalg.eigvalsh(update[0]).min()>0
        changed.append(update[0])
    assert not np.allclose(*changed)


def test_no_information_is_identity():
    _,a,b = memory(1).prior
    for mode in (True,False):
        g,r = retained.complete(a,b,a,b,mode)
        np.testing.assert_array_equal(g,a)
        np.testing.assert_array_equal(r,b)


def test_later_release_preserves_apparatus_and_changes_drift():
    for i in range(4):
        a,b = second.ORIGINAL(i),second.condition(i)
        assert a[:2]==b[:2] and a[2][1]==b[2][1]
        assert a[2][0][0]!=b[2][0][0] and a[2][0][1]!=b[2][0][1]


def test_archive_origin_and_last_action_alignment():
    u = np.arange(20).reshape(4,5)/100
    r = np.vstack((np.zeros(5),u.cumsum(0)))
    q = r+.02
    for measured in (False,True):
        x,origin = transfer.code(r,q,u,np.ones(5),measured)
        np.testing.assert_allclose(origin,(q if measured else r)[0])
        np.testing.assert_allclose(x[1:5,3],u)
        np.testing.assert_allclose(x[:5,1],0 if measured else .02)
        np.testing.assert_allclose(x[4,0],u.sum(0))
        np.testing.assert_array_equal(x[5:,1:],0.)


def test_repeat_releases_have_new_positions_and_independent_drift():
    from scripts.continual import encounter_repeat as repeat
    for i in range(4):
        for prior in (second.ORIGINAL,second.condition):
            a,b = prior(i),repeat.condition(i)
            assert a[:2]==b[:2] and a[2][1]==b[2][1]
            assert a[2][0][0]!=b[2][0][0] and a[2][0][1]!=b[2][0][1]


def test_command_lead_is_not_encoder_lead():
    from scripts.continual.encounter_repeat_score import differences
    def record(d):
        return dict(record=dict(history=[[None,0],[None,0],[None,d]],
                    tape=dict(actions=[[0],[d],[0]],events=[dict(kind='contact',time=1.5/60)])))
    r = differences(record(0),record(1))
    assert r['precommand'] and not r['premotion']
