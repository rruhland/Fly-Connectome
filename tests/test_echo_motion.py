"""CL1988. A vectorized forecast must agree with individual timestamped learners."""
import numpy as np
import pytest
from scripts.continual import echo_motion as motor,echo_motion_train as train


@pytest.mark.parametrize("mode",["carry","reset","fixed"])
def test_cl1985_parity_including_boundary(mode):
    rng=np.random.default_rng(36)
    w=train.model("large")
    n=5
    group=motor.Monitor(w,n,mode)
    actors=[motor.response.Memory(w,mode=mode) for _ in range(n)]
    for _ in range(2):
        group.start()
        for m in actors:
            m.begin([0]*3,[0]*3,0.)
        for k in range(17):
            r=rng.integers(-7,8,(n,3))
            q=rng.integers(-4,5,(n,3))
            got=group.issue(r)
            with pytest.raises(RuntimeError):
                group.predict()
            group.measure(q)
            for i,a in enumerate(actors):
                y=a.forecast(r[i],(k+motor.PHASE)/30.,(k+1)/30.)
                np.testing.assert_allclose(got[i],y,atol=1.e-11,rtol=0.)
                a.measure(q[i],(k+1)/30.)
                np.testing.assert_allclose(group.w[i],a.W,atol=1.e-11,rtol=0.)
                np.testing.assert_allclose(group.p[i],a.P,atol=1.e-13,rtol=0.)


def test_three_read_anticipation_uses_only_prior_receipts():
    import copy
    rng=np.random.default_rng(80)
    m=motor.Monitor(train.model(),7)
    m.start()
    for k in range(22):
        m.issue(rng.integers(-15,16,(7,3)))
        m.measure(rng.integers(-7,8,(7,3)))
        initial,dy,impulse=m.predict()
        for delta in (0.,1.):
            trial=copy.deepcopy(m)
            for j in range(3):
                pred=trial.issue(m.ref+delta)
                trial.measure(pred)
                if j==0 and delta==0.:
                    np.testing.assert_allclose(initial,pred-m.q,atol=1.e-12)
            np.testing.assert_allclose(dy+delta*impulse,pred-m.q,atol=1.e-12)


def test_identity_before_adaptation_and_isolation_across_lanes():
    rng=np.random.default_rng(802)
    w=np.load(train.audit.MOTORS["quick"])["weights"]
    n=6
    m=motor.Monitor(train.model(),n)
    m.start()
    for k in range(20):
        gap=rng.uniform(0.,.2,n)
        v=rng.uniform(-2.,2.,n)
        u=motor.move(motor.extend(w),m,gap,v)
        old=motor.rate.rates(w,m.ref,m.step,m.q,m.dq,gap,v)
        np.testing.assert_array_equal(u,old)
        m.issue(m.ref+u)
        m.measure(rng.integers(-4,5,(n,3)))
    assert not np.allclose(m.w[0],m.w[1])
    g=motor.Monitor(train.model(),2)
    g.start()
    g.issue(np.zeros((2,3)))
    g.measure(np.ones((2,3)))
    np.testing.assert_array_equal(g.w[1],train.model())
    with pytest.raises(RuntimeError):
        g.measure(np.zeros((2,3)))


def test_external_practice_releases_keep_body_and_reject_pose_oracle():
    a,b=train.draws(np.random.default_rng(35),24)
    np.testing.assert_array_equal(a.params[:,:115],b.params[:,:115])
    assert not np.array_equal(a.params[:,115:121],b.params[:,115:121])
    assert not np.array_equal(a.errors,b.errors)
    with pytest.raises(ValueError):
        list(train.draws(np.random.default_rng(2),1,kind="bad"))
    with pytest.raises(ValueError):
        motor.Monitor(train.model(),1,mode="bad")
