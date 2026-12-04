import numpy as np

from scripts.experimental import tt486_switching_joint_pupil as t


def test_filter_can_revise_a_persistent_mode_from_a_new_observation():
    a=np.array([[.98,.02],[.03,.97]])
    p=np.array([.95,.05])
    hold=t.posterior_step(p,a,np.array([.5,.5]),np.array([0.,.1]))
    switch=t.posterior_step(p,a,np.array([.5,.5]),np.array([0.,5.5]))
    assert hold[0]>.85 and switch[1]>.8
    assert abs(switch.sum()-1.)<1.e-12


def test_baum_uses_complete_release_specific_sequences_and_normalizes():
    e=np.array([[1.,.05],[.4,.7],[.12,1.],[1.,.04]])
    k,g=t.packed_indices([(0,3,12),(3,4,17)])
    w,j,ll=t.baum(e,np.array([[.9,.1],[.1,.9]]),np.array([.5,.5]),k,g)
    assert np.max(np.abs(w.sum(1)-1.))<1.e-10
    assert abs(j.sum()-2.)<1.e-10
    assert w[3,0]>.9 and np.isfinite(ll)


def test_first_public_receipt_stays_exact_incumbent(monkeypatch):
    d=dict(start=np.array([.25]*4),matrix=np.eye(4),support_scale=np.ones(40))
    monkeypatch.setattr(t,"read",lambda:(d,None))
    p=t.Router(np.zeros(6),"switch")
    u=np.array([.1,.2,.3,-.3,.1,0.])
    result=p.issue(np.array([0.,-.8,1.,0.,-3.,0.]),np.zeros(6),np.zeros(6),np.ones(6),
                   u,0,(-np.ones(6),np.ones(6)))
    assert np.array_equal(u,result) and p.stats["first_protected"]==1
