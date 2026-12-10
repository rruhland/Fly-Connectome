from types import SimpleNamespace
import numpy as np
import pytest
from scripts.experimental import tt532_protected_selector as A,tt532_protected_report as R


def dummy(monkeypatch):
    monkeypatch.setattr(A.S.older,'phase_on_this_clock',lambda *_:1)
    monkeypatch.setattr(A.S.Player,'command',lambda self,*arg: self.credit.eligible())
    t=A.Protected.__new__(A.Protected);t.credit=A.S.Credit();t.first_protected=None
    t.arm=SimpleNamespace(prior=None,enabled=False,nominal_reference=None)
    return t


def test_first_eligible_is_stock_exempt_without_reserving_a_second_reply(monkeypatch):
    a=dummy(monkeypatch);x=np.array([.05,-.65,1.,.1,-3.,0.]);q=np.zeros(6)
    assert a.command(1,x,q,q) is False  # publicly delivered receipt not established yet
    a.credit.referee('legal_return',-1,2)
    assert a.command(3,x,q,q) is False
    assert a.first_protected['receipt']==1 and a.credit.active is None
    assert a.command(4,x,q,q) is False  # the same protected receipt cannot be reopened
    a.credit.referee('legal_return',1,17);a.credit.referee('legal_return',-1,48)
    assert a.command(49,x,q,q) is True


def test_first_eligible_can_be_later_than_first_real_ball(monkeypatch):
    a=dummy(monkeypatch);q=np.zeros(6);x=np.array([0.,-.61,1.,0.,-3.,0.])
    a.credit.referee('legal_return',-1,2)
    a.command(3,None,q,q)
    assert a.first_protected is None
    a.credit.referee('legal_return',1,17);a.credit.referee('legal_return',-1,48)
    a.command(49,x,q,q)
    assert a.first_protected['receipt']==2


def test_native_opening_comparison_ignores_later_differences_but_rejects_early_ones():
    d=dict(card=dict(id=10),shot=dict(id=10),offers=1,counted_times=[.035],
           terminal=dict(time=.10),events=[dict(kind='legal_return',time=.035)],actions=[[i]for i in range(6)])
    assert R.opening(d,dict(d,actions=[*d['actions'][:3],[7]]))['paid']
    with pytest.raises(ValueError):R.opening(d,dict(d,actions=[[7],*d['actions'][1:]]))
