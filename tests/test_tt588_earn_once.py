import numpy as np

from scripts.experimental import tt588_earn_once as study


def test_score_latch_ignores_service_and_waits_for_played_arm_award():
    l=study.PublicAward(0)
    l.hear([1],0)
    assert not l.released
    l.hear([],1)
    assert not l.released
    l.hear([-1],2)
    assert not l.released
    l.hear([1],4)
    assert l.released and l.settle_clock==4
    l.hear([-1,1],9)
    assert l.settle_clock==4


def test_start_from_won_point_remains_stock():
    l=study.PublicAward(1)
    l.hear([1,-1,1],6)
    assert l.released and l.prior and l.settle_clock is None


def test_same_live_incumbent_runs_before_and_after_award(monkeypatch):
    class FakeBase:
        def __init__(self):
            self.t=0
        def command(self,*a):
            self.t+=1
            return np.array([self.t],float)
    class FakeField:
        def __init__(self,*a):
            self.fixed=FakeBase()
            self.changed=0
        def command(self,*a):
            self.changed+=1
            return self.fixed.command(*a)+.20
        def audit(self):return dict(material=self.changed)
    monkeypatch.setattr(study.M,'Player',FakeField)
    a=study.EarnOnce(None,None,0)
    args=tuple(None for _ in range(6))
    np.testing.assert_allclose(a.command(*args),[1.2])
    a.receive([1])
    np.testing.assert_allclose(a.command(*args),[2.2])
    a.receive([-1])
    np.testing.assert_allclose(a.command(*args),[3.2])
    a.receive([1])
    np.testing.assert_allclose(a.command(*args),[4.])
    assert a.audit()==dict(material=3,switch_clock=2,prior_award=False,last_active=2,
                           ordinary_clocks=1,continuous_incumbent=4)
