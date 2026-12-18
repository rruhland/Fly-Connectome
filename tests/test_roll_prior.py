import numpy as np
import pytest
from scripts.continual import achieved_motion as body, pooled_return as pooled
from scripts.continual import mount_guard as guard, pan_lead as pan, pan_lead_score as yaw
from scripts.continual import body_retest as drop, body_retest_score as score


def test_motor_prior_is_counted_once_and_never_crosses_resets():
    def run(groups):
        p = body.Policy(np.full(5,.25))
        for x in groups:
            p.reset()
            for i in range(5):
                p.observe(np.full(5,x*i),np.zeros(5),True)
                p.record(np.full(5,x))
        return p
    a,b,c = run([.2]),run([.2,.3]),run([.2,-.5])
    out = pooled.pool(a,[b,c])
    ref = run([.2,.3,-.5])
    assert out.n==ref.n and not out.recent and out.previous is None
    np.testing.assert_allclose(out.gram,ref.gram)
    np.testing.assert_allclose(out.target,ref.target)
    assert a.n==50 and len(a.recent)==5


def test_earlier_external_observation_and_feedback():
    assert pan.signal(None)==pan.signal([.5,0.,0.,0.,1.])==0
    assert pan.signal([-.35,0.,0.,0.,-2.])==1
    assert pan.signal([.25,0.,0.,0.,-2.])==-1
    u = np.zeros((pan.H,5))
    limits = np.array([[.05]*5,[-2.]*5,[2.]*5])
    late = pan.control('delayed',1,u,limits,-.9)
    early = pan.control('coordinated',1,u,limits,-.9)
    q = np.zeros(5)
    assert not late(0,q,q).any()
    assert early(0,q,q)[0]==.8
    moved = q.copy()
    moved[0] = .04
    assert early(1,moved,q)[4]<0
    assert not pan.control('pan',1,u,limits,-.9)(0,moved,q)[4]


def test_face_angle_has_no_sign_ambiguity():
    v = yaw.yaw_error([0.,1.,.32,0.,-2.,0.],np.array([[.5,1.,0.],[-.5,-1.,0.]]))
    np.testing.assert_allclose(v,np.arctan(.5))


def test_both_rigs_and_first_contact_required_for_replication():
    def entry(n):
        return dict(first_contact_s=.22,flights=n)
    rows = [dict(online=entry(6),frozen=entry(4)) for i in range(4)]
    assert score.verdict(rows,'frozen')['replicated']
    rows[0]['online'].update(first_contact_s=None,flights=0)
    assert not score.verdict(rows,'frozen')['replicated']
    for i in range(2):
        assert drop.condition(2*i)[2]==drop.condition(2*i+1)[2]


@pytest.mark.parametrize('invalid',[None,True,2.01,float('nan'),float('inf')])
def test_mount_rejects_unknown_angle_before_reading_data(invalid):
    with pytest.raises(ValueError):
        guard.motor(None,invalid,'online')
