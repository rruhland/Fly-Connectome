"""Offline response forecasts and matched command-credit diagnostics."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.label_audit import Audit, paired
from scripts.bouncing.label_score import component, exchanges, rotate_fit, slow_return
from scripts.continual.bounce_compete import Competitive
from scripts.continual.bounce_retain import Retained, median


def bank():
    g = np.tile(.05*np.eye(8),(45,1,1))
    return SimpleNamespace(prior=(None,g,g[:,:,0].copy()),stride=np.full(5,.08))


def learner(broken=False):
    from scripts.continual.shared_moments import Joint
    return Competitive(SimpleNamespace(model=Joint(bank(),"carry")),broken=broken)


def trace(n=18):
    rng = np.random.default_rng(709)
    ref = np.cumsum(rng.normal(0.,.01,(n+1,5)),axis=0)
    q = ref[:-1]+rng.normal(0.,.002,(n,5))
    return np.stack((q,ref[:-1],ref[1:]),axis=1)


def fit(model,rows):
    for i,(q,ref,issued) in enumerate(rows):
        model.observe(2*i,q,ref)
        model.acknowledge(issued)


def test_same_history_matches_actual_pre_update_inverse():
    rows = trace()
    audit = Audit(bank())
    audit.drop(rows)
    live = learner()
    fit(live,rows)
    p = live.proj[2]
    np.testing.assert_allclose(audit.g+audit.xx,p@live.model.gram[5]@p.T,atol=1.e-12)
    np.testing.assert_allclose(audit.b+audit.xy,p@live.model.rhs[5],atol=1.e-12)
    assert audit.report()["opening"]["axes"]==15
    assert audit.report()["later"]["axes"]==30
    assert audit.report()["all"]["axes"]==45
    first = audit.errors[0][3]
    for k in ("online","precision","rotated","signal","fresh"):
        np.testing.assert_allclose(first[k],first["table"],atol=1.e-12)
    assert not np.allclose(first["cold"],first["table"])


def test_rotation_separates_fit_from_confidence():
    changed,broken = learner(),learner(True)
    rotate_fit(changed)
    for m in changed,broken:
        fit(m,trace())
    np.testing.assert_allclose(changed.model.gram,broken.model.gram)
    np.testing.assert_allclose(changed.model.rhs,broken.model.rhs,atol=1.e-12)
    assert not np.allclose(changed.evidence,broken.evidence)


def test_readout_decomposition_preserves_learning_and_prior():
    m = learner()
    rhs = m.model.rhs.copy()
    fit(m,trace())
    m.weights = lambda:np.full(len(m.prior),.6)
    joint = m.coefficient(6)
    prior = m.prior[2].copy()
    old = m.export()
    values = []
    for mode in ("precision","signal","reverse_signal"):
        component(m,rhs,mode)
        c = m.model.coefficient(6)
        values.append(c.copy())
        c[:] = 0
        np.testing.assert_array_equal(m.model.coefficient(5),m.original(5))
    precision,signal,reverse = values
    np.testing.assert_allclose(precision+signal-prior,joint)
    np.testing.assert_allclose(joint+reverse,2*precision)
    np.testing.assert_array_equal(m.prior[2],prior)
    np.testing.assert_array_equal(old.rhs,m.model.rhs)
    np.testing.assert_array_equal(old.evidence,m.evidence)


def test_forecasts_ignore_intervening_commands_and_future_encoders():
    a,b = Audit(bank()),Audit(bank())
    rows = trace()
    a.drop(rows)
    changed = rows.copy()
    changed[1:3,0] += .014
    changed[1,2] += .021
    changed[2,1] += .021
    b.drop(changed)
    for k,error in a.errors[0][4].items():
        np.testing.assert_array_equal(error,b.errors[0][4][k])
    expected = abs(np.degrees((rows[3,0]-rows[0,0])[1:4]))
    np.testing.assert_allclose(expected,a.errors[0][4]["still"])


def test_switch_is_for_reporting_only():
    a,b = Audit(bank()),Audit(bank())
    for model in a,b:
        model.drop(trace())
    a.drop(trace(),switch=True,first=True)
    b.drop(trace())
    assert a.report()["all"]==b.report()["all"]
    assert a.report()["first"]==a.report()["switch"]
    assert "first" not in b.report()
    assert a.report()["first"]["axes"]==15
    first = a.errors[0][4]
    np.testing.assert_allclose(first["retained"],first["swapped_prior"])


def test_no_cross_attempt_intervals_or_gap_training():
    audit = Audit(bank())
    audit.drop(trace(3))
    audit.drop(trace(3))
    assert audit.report()=={}
    assert not audit.xx.any()
    rows = trace()
    rows[2,1] += .01
    with pytest.raises(ValueError):
        audit.drop(rows)
    with pytest.raises(ValueError):
        Audit(bank(),0)
    log = [dict(sampled=i,q=q,ref=r,issued=u) for i,(q,r,u) in enumerate(trace())]
    np.testing.assert_array_equal(exchanges(log,3),trace()[3:])
    assert exchanges(log,None)==[]


def test_retention_carries_bounded_preferences_only():
    model = Retained()
    for q,r,u in trace():
        model.observe(q,r)
        model.acknowledge(u)
    saved = model.export()
    other = Retained(saved)
    assert other.measured is other.expected is other.home is None
    assert not other.queue.any() and not other.q.any()
    assert other.penalty.max()<=1.6 and other.penalty.max()>0.
    saved.fill(0.)
    assert other.penalty.any()
    for _ in range(5):
        other.observe(np.zeros(5),np.zeros(5))
        other.acknowledge(np.zeros(5))
    np.testing.assert_allclose(other.export(),other.penalty/2)
    with pytest.raises(ValueError):
        Retained(np.full_like(saved,np.nan))


def test_weighted_median_uses_each_joint_separately():
    values = np.array([[1,3,2],[4,2,1],[3,1,3]])
    weights = np.array([[.9,.4,.2],[.05,.2,.7],[.05,.4,.1]])
    np.testing.assert_array_equal(median(values,weights),[1,2,1])


def test_unobserved_return_and_first_changed_output():
    hits = [dict(active=True,rise=50,speed=.02,ms=t) for t in (145,250)]
    good = dict(targets=[[120,1]],hits=hits,settled=True)
    missed = dict(targets=[],hits=hits,settled=None)
    panel = dict(cases=dict(x=dict(rows=[dict(a=good,b=missed)]),
                            y=dict(rows=[dict(a=missed,b=good)])))
    result = paired([panel],"a","b")
    assert result["counts_wins_losses"]["before"]==[2,1,1]
    assert result["net"]==0 and result["without_best"]==-1


@pytest.mark.parametrize("mode",["gap","rising","falling","pending"])
def test_reversal_cannot_start_or_increase_motion(mode):
    action = np.array([.5,-.2,0.,.3,-.2])
    r = slow_return(action,np.array([.8,-1.,-.7]),np.ones(3),mode)
    np.testing.assert_array_equal(r[[0,1,2,4]],action[[0,1,2,4]])
    assert 0.<=r[3]<=action[3]
