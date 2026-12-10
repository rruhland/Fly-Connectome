from scripts.experimental import tt551_rally_curriculum as C
import numpy as np


def test_exact_ordinary_and_continuous_contraction():
    a=dict(id=3123,seed=1801,reply_seed=7891,exposure='lateral')
    for j in (0,1,4):
        x=np.array(C.ORD(a,j))
        assert C.law(a,j,1.)==tuple(x)
        assert np.allclose(C.law(a,j,.5), (C.CENTER+x)/2)
    assert C.law(a,1,.16)!=C.law(a,4,.16)


def test_untrained_readout_preserves_stock_and_fits_signed_reward():
    f=np.array([1.,0.,0.,0.])
    assert np.array_equal(C.Readout().mean(f),[0.,0.])
    rows=[dict(cue=f.tolist(),gain=[s*.08,0.],objective=float(s>0))
          for s in (-1,1)*12]
    m=C.Readout(rows)
    h=m.mean(f)
    assert 0.<h[0]<=.13 and abs(h[1])<1.e-12


def test_legal_winning_credit_without_next_is_not_removed():
    E=[dict(kind='legal_return',side=-1),dict(kind='legal_return',side=1),dict(kind='point',winner=1)]
    row=dict(events=E,placements=dict(delivered=[dict(far_contact={'time':.55},near_contact={'time':1.15})]))
    z=C.receipt_credit(row,[dict(slot=0,t=50),dict(slot=1,t=150)])
    assert z[0]['objective']==1. and z[0]['legal'] and not z[0]['powered']
    assert z[1]['objective'] is None


def test_only_visible_direction_change_rearms_live_actor(monkeypatch):
    class DeliberateStock:
        def command(self,*args):
            return np.zeros(6)
    monkeypatch.setattr(C,'BASE',lambda role:DeliberateStock())
    a=C.Learner(C.Readout(),None,False)
    q=np.zeros(6);rails=(q,q,np.ones(6),-np.ones(6),np.ones(6))
    incoming=np.array([0.,-.6,1.1,0.,-4.,-.5])
    outbound=incoming.copy();outbound[4]=2.
    a.command(incoming,*rails)
    assert len(a.rows)==1 and not a.rows[-1]['closed']
    a.command(None,*rails)
    a.command(incoming,*rails)
    assert len(a.rows)==1
    a.command(outbound,*rails)
    assert len(a.rows)==1 and a.rows[-1]['closed']
    a.command(incoming,*rails)
    assert len(a.rows)==2 and not a.rows[-1]['closed']
