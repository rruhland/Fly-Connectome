from types import SimpleNamespace

import numpy as np

from scripts.experimental import tt584_population_motor as motor
from scripts.experimental import tt584_population_course as course


def test_physical_basis_normalizes_requested_field_rms():
    m=motor.setup()
    b=motor.MotorBasis(m)
    assert len(set(m['source_ids']))==len(m['examples'])==15
    np.testing.assert_allclose(b.axes.T@b.axes,np.eye(4),atol=1e-12)
    assert .87 < m['attained_energy'] < .90
    np.testing.assert_allclose(b.rms(b.unit(np.arange(motor.DIM))),1.)


def test_incoming_feedback_settles_same_clock_and_measures_after_rails(monkeypatch):
    class DummyBase:
        def command(self,*args):
            return np.zeros(6)
    class DummyBlade:
        def center_at(self,q):
            return np.array([q[0],-1.4,.12])
    monkeypatch.setattr(motor.C.A.skill.P,'Player',lambda _:DummyBase())
    monkeypatch.setattr(motor.body,'Blade',DummyBlade)
    b=SimpleNamespace(axes=np.eye(5)[:,:4])
    w=np.zeros((motor.ROWS,motor.COLS));w[0,1]=.7
    q=np.zeros(6);stride=np.ones(6);ref=np.zeros(6);lo=-np.ones(6);hi=np.ones(6)
    hi[0]=.055
    x=np.array([.25,-.85,.17,.4,-3.,.1])
    p=motor.Player(w,b)
    no=p.command(None,q,ref,stride,lo,hi)
    altered=p.command(x,q,ref,stride,lo,hi)
    q[0]=.5
    opposite=p.command(x,q,ref,stride,lo,hi)
    q[0]=0.
    returned=p.command(np.r_[x[:4],3.,x[5]],q,ref,stride,lo,hi)
    np.testing.assert_array_equal(no,np.zeros(6))
    np.testing.assert_array_equal(returned,np.zeros(6))
    assert 0.<altered[0]<=.055
    assert opposite[0]<-.16
    assert p.audit()['material']==2
    assert p.audit()['first']==1
    assert p.audit()['eligible']==2
    np.testing.assert_allclose(p.audit()['rms'], np.linalg.norm([altered[0],opposite[0]])/np.sqrt(10))
    assert not motor.Player(np.zeros(motor.DIM),b).nonzero


def test_training_cap_early_credit_and_old_loss():
    assert course.utility(10)==course.utility(50)
    assert course.utility(2)-course.utility(1) > course.utility(4)-course.utility(3)
    cases=[{'width':'compact'},{'width':'lateral'},{'width':'lateral','source':'old','n':13}]
    better=[{'r':{'score':3,'opening':True}},
            {'r':{'score':2,'opening':True}},
            {'r':{'score':9,'opening':True}}]
    worse=[{'r':{'score':3,'opening':True}},
           {'r':{'score':2,'opening':True}},
           {'r':{'score':0,'opening':False}}]
    assert course.payoff(cases,better,'r')['value']>course.payoff(cases,worse,'r')['value']
