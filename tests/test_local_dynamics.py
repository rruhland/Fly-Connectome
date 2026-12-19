import numpy as np
from scripts.continual import joint_lead as lead, local_dynamics as local
from scripts.continual import actuator_lead as motor, rival_track as views, public_lead as public


def test_joint_resolution_never_reveals_the_other_bit():
    z = np.array([0.,-1.4,-.6,.9,-.75])
    bits = (True,True,False)
    full = lead.target('three',bits,z,10,30)
    np.testing.assert_array_equal(lead.target('pan',bits,z,10,30),np.r_[full[:4],z[4]])
    np.testing.assert_array_equal(lead.target('roll',bits,z,10,30),np.r_[z[0],full[1:]])
    np.testing.assert_array_equal(lead.target('preview',bits,z,21,30)[[0,4]],z[[0,4]])
    np.testing.assert_array_equal(lead.target('preview',bits,z,22,30),full)


def test_transition_prediction_precedes_learning():
    model = local.Memory()
    q = np.zeros(5)
    u = np.full(5,.02)
    np.testing.assert_allclose(model.step(q,q,q,u,.5*u),u)
    pred = model.step(q,q,q,u)
    assert np.all(.5*u<pred) and np.all(pred<u)
    assert model.n==1


def test_batched_tree_includes_new_transitions():
    model = local.Memory()
    x = np.zeros((5,15))
    for i in range(256):
        model.store(x+10.,np.ones(5)*.04)
    assert model.cut==256
    np.testing.assert_allclose(model.read(x),0.)
    model.store(x,np.full(5,-.01))
    np.testing.assert_allclose(model.read(x),-.01*40./41.)
    assert model.n==257


def test_adapter_no_motion_and_capped_correction():
    step = motor.UNIT
    limits = np.array([[.08]*5,[-1.]*5,[1.]*5])
    origin = np.zeros(5)
    target = np.array([0,2,7,-4,-8])*step
    a = motor.Adapter('simple')
    a.observe(origin)
    _,sent = a.write(2,origin,target,limits)
    np.testing.assert_allclose(sent/step,[0,3,8,-6,-8])
    assert a.changed==[2]
    b = motor.Adapter('cold')
    b.observe(origin)
    b.write(2,origin,target,limits)
    assert b.memory.n==0
    b.observe(target/2)
    assert b.memory.n==1
    np.testing.assert_array_equal(b.write(4,target,target,limits)[1],target)


def test_deadlines_and_cancellation():
    seq = [(False,None)]*22
    assert public.trigger(seq,3)==15
    seq[9]=(False,[0.,1.11,1.,0.,2.,0.])
    assert public.trigger(seq,3)==9
    seq[7]=(False,[0.,1.1,1.,0.,-1.,0.])
    assert public.trigger(seq,3) is None
    for first in (31,32):
        a,b,c = views.exposures(first)
        assert b-a==c-b==2 and c%2==0 and first-c in (10,11)


def test_side_conversion_depends_on_optical_displacement():
    from scripts.continual.posture_sign import pan, offsets
    class Camera:
        def pose(self,q):
            return (q[:,0]*np.sign(q[:,2]))[:,None]
    d = offsets(Camera())
    np.testing.assert_allclose(d,[-1.5,3.])
    for extended in (False,True):
        assert pan(d,.2,extended)==extended
        assert pan(d,-.2,extended)!=extended
        assert pan(d[::-1],.2,extended)!=extended
    with np.testing.assert_raises(ValueError):
        pan([0.,1.],.1,False)
