from types import SimpleNamespace

import numpy as np
import pytest

from scripts.experimental import tt141_optical_fusion as f


def test_fixed_calibration_preserves_old_vertical_and_advances_neither_clock():
    old=np.array([.08,-.9,.92,.10,-3.2,1.0]); dense=np.array([.10,-.95,.91,.11,-3.3,.9])
    assert f.compatibility(old,dense)=='joint_inbound'
    latest=f.Current(.25,f.combine(old,dense),True)
    p,v=latest.advance(.25)
    assert np.allclose(p,[.10,-.95,.92]) and np.allclose(v,[.11,-3.3,1.0])
    with pytest.raises(ValueError,match='future'):
        latest.advance(.3)
    p[2]=9.
    assert latest.advance(.25)[0][2]==.92


def test_ambiguous_table_reversal_falls_back_no_rgb_phase_mix():
    a=np.array([.08,-.9,.84,.10,-3.2,1.0]); b=a.copy(); b[5]=-1.
    assert f.compatibility(a,b)=='rebound_disagrees'
    b[2]=.80
    assert f.compatibility(a,b)=='position_disagrees'
    b[2]=.812
    assert f.compatibility(a,b)=='near_unsettled_table'


def test_nocausal_weight_credit_until_a_measured_later_delivered_exposure():
    m=f.DelayedCovariance()
    acceleration=np.array([0.,0.,-9.81]); h=f.LABEL_DELAY
    initial=np.array([0.,-1.,1.2]); velocity=np.array([0.,-4.,0.]); dense_error=np.r_[.012,0.,0.,0.,0.,0.]
    def motion(t):return np.r_[initial+t*velocity+.5*t*t*acceleration,velocity+t*acceleration]
    with pytest.raises(ValueError,match='Future image'):
        m.ingest(h,motion(h)[:3],delivered_by=0.)
    for tick in range(12):
        t=tick/60; old=motion(t)
        m.ingest(t,old[:3],delivered_by=t)
        assert m.n==max(0,tick-3)
        m.plan(t,old,old+dense_error)
    assert m.weights[0]<.9
    low_timestamp=.200
    m.ingest(low_timestamp,[0.,-1.8,.8],delivered_by=low_timestamp)
    m.ingest(.215,motion(.215)[:3],delivered_by=.215)
    assert m.n==8


def test_attach_only_substitutes_engine_input_at_current_time():
    now=.5; old=np.array([.08,-.9,.92,.10,-3.2,1.0]); dense=np.array([.10,-.95,.91,.11,-3.3,.9])
    class Flight(f.Current):
        rms=.5
        depth_sigma=.02
    legacy=SimpleNamespace(latest=Flight(now,old,True),filter=object())
    pairs=[]; observe=lambda *args:pairs.append(args)
    model=SimpleNamespace(begin=lambda:None,engine=SimpleNamespace(twin=SimpleNamespace(control_dt=.5),observe=observe),step=object(),priors=object())
    class Session:
        points=[]
        result=((dense,np.ones(3)),SimpleNamespace(time=.4))
        def begin(self):pass
        def fit(self,t):return self.result
    session=Session(); q=np.zeros(6); reference=np.ones(6); step=model.step; priors=model.priors
    with f.attach(model,session) as notes:
        model.begin(); model.engine.observe(1,legacy,q,reference)
        t,tracker,u,r=pairs[-1]
        assert t==1 and u is q and r is reference
        assert tracker.latest.time==now and tracker.latest.bounced
        assert np.allclose(tracker.latest.advance(now)[0],[.10,-.95,.92])
        assert np.allclose(tracker.filter.rotation(now),np.zeros(3))
        assert model.step is step and model.priors is priors
        session.result=None
        model.engine.observe(1,legacy,q,reference)
        assert pairs[-1][1] is legacy
        assert [n['source'] for n in notes['decisions']]==['fused','legacy']
    assert model.engine.observe is observe
