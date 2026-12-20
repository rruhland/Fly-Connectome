import numpy as np
import pytest
from scripts.continual import interface_credit as credit, moving_forecast as job
from scripts.continual import spatial_feedback as space, available_cue as guard
from scripts.continual import crossing_memory as clock


def test_measurement_hold_uses_previous_odd_encoder_and_keeps_phase():
    x = np.arange(35).reshape(7,5)/100
    before = x.copy()
    np.testing.assert_array_equal(credit.sensor(x,'held'),credit.sensor(x,'quantized')[[0,0,1,1,3,3,5]])
    np.testing.assert_array_equal(x,before)


def test_redirect_preserves_motor_observations_and_writes():
    gram = np.tile(np.eye(8),(45,1,1))
    old = job.live.approach.Update(np.ones(5),(gram[:,:,0],gram,gram[:,:,0]),
                    np.ones((3,4,5)),np.array([3,6,9]),False)
    new = job.live.approach.Update(np.ones(5),(gram[:,:,0],gram,gram[:,:,0]),
                    np.full((3,4,5),.25),np.array([2,4,7]),False)
    for i in range(4):
        old(i,np.full(5,i*.02),np.full(5,i*.03))
    state = [v.copy() for v in (old.gram,old.rhs,old.previous,old.last,old.older)]
    job.redirect(old,new,4)
    assert old.t==old.end==7
    np.testing.assert_array_equal(old.target,np.full(5,.25))
    for a,b in zip(state,(old.gram,old.rhs,old.previous,old.last,old.older),strict=True):
        np.testing.assert_array_equal(a,b)


def test_revision_elapsed_time_and_no_optical_global_mutation():
    a,b = [0,.1,1.4,.1,-4.,-1.],[0.,-.05,1.36,.1,-4.4,-1.4]
    d,w = job.optics.change(a,b)
    np.testing.assert_array_equal(job.innovation(a,b,4),d*w)
    assert not np.allclose(job.innovation(a,b,2),d*w)
    assert job.optics.K==4
    assert not job.innovation(a,None,2).any()


def test_fifth_visible_rising_packet_does_not_count_missing_frames():
    def frame(v,y=0.):
        return [0.,y,1.,0.,-1.,v]
    r = space.Rise()
    assert not any(r.observe(x) for x in (frame(1.),frame(-1.),frame(.4),frame(.2),
                                         None,frame(.1),frame(0.)))
    assert r.observe(frame(-.1))
    assert not r.observe(frame(-.4))


def test_calibration_uses_independent_coordinates_and_ridge():
    f = space.Calibration()
    np.testing.assert_array_equal(f.read(),np.zeros(2))
    f.update(np.array([.01,-.02]),np.array([.01,.02]))
    np.testing.assert_array_equal(f.read(),[.5,0.])
    assert f.n==1


def test_initial_projection_exception_and_other_errors(monkeypatch):
    assert not guard.available('credit',None,True)
    x = [0.,.12,.99,.32,-1.09,1.78]
    assert guard.eligible('credit',x,True) and not guard.available('credit',x,True)
    assert guard.available('credit',[0.,.12,1.3,0.,-4.,-1.],True)
    def error(x):
        raise ValueError('malformed')
    monkeypatch.setattr(guard.cam,'flight',error)
    with pytest.raises(ValueError,match='malformed'):
        guard.available('credit',x,True)


def test_table_fragments_do_not_cross_time_resets_gaps_or_reversals():
    z = [1.,.99,.97,.94,.96,.94,.91,.87]
    p = np.array([[i/30,0.,0.,v] for i,v in enumerate(z)])
    a = list(clock.fragments(p))
    np.testing.assert_allclose(a,[[.03,.45,1/30,.9],[.04,.75,1/30,1.2]])
    assert len(list(clock.fragments(np.vstack((p,p)))))==4
    p[2,3] = np.nan
    assert len(list(clock.fragments(p)))==1
    assert len(list(clock.fragments(p[[0,1,3,4,5,7]])))==0


def test_arm_exchange_copies_without_transplanting_policy_or_sharing_writes():
    from types import SimpleNamespace as Obj
    from scripts.continual import memory_fork as fork
    def agent(k):
        return Obj(player=Obj(mode=k,model=Obj(prior=(np.array([k]),)),memory=Obj(n=k)))
    a,b = agent(1),agent(2)
    c = fork.exchange(a,b)
    assert c.player.mode==1 and c.player.memory.n==2
    assert c.player.model.prior[0][0]==2
    c.player.model.prior[0][0] = 3
    assert a.player.model.prior[0][0]==1 and b.player.model.prior[0][0]==2
