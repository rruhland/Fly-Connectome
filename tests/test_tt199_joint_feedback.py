import numpy as np

from scripts.experimental import tt199_joint_feedback as p
from scripts.experimental import tt199_native_search as suite


def obs(history,x,omega):
    ref=np.ones(6)*.06;q=np.zeros(6)
    for i in range(8):
        a=np.asarray(x,dtype=float).copy();a[0]-=omega*(7-i)
        f=history.observe(a,q,ref)
    return f


def test_zero_is_exact_and_temporal_output_is_feedback_not_a_tape():
    x=[.01,-.92,1.045,.035,-3.5,-.2];u=np.array([.01,.19,.31,-.21,.8]);w=np.ones(p.SHAPE)*.3
    a,b=p.History([0]*6),p.History([0]*6)
    f=obs(a,x,.01);g=obs(b,x,-.01)
    assert np.array_equal(a.choose(np.zeros(p.SHAPE),f,p.envelope(x),u,False),u)
    assert f.shape==(5,14) and not np.array_equal(f,g)
    assert not np.array_equal(a.choose(w,f,1.,u,False),b.choose(w,g,1.,u,False))


def test_active_secure_plan_restricts_motor_authority_and_keeps_limits():
    x=[.1,-1.,1.06,0.,-3.5,.2];u=np.array([.79,.3,0.,-.4,-.8]);w=np.ones(p.SHAPE)*.3
    a,b=p.History([0]*6),p.History([0]*6);f=obs(a,x,0);g=obs(b,x,0)
    move=a.choose(w,f,1.,u,False);safe=b.choose(w,g,1.,u,True)
    assert np.max(abs(safe))<=.8 and np.max(abs(move))<=.8
    assert np.linalg.norm(safe-u)<np.linalg.norm(move-u)
    assert p.envelope([0.,0.,1.02,0.,3.,0.])==0.


def test_antithetic_direction_losing_routine_cannot_supply_learning():
    fail={'paid':False,'answered':False}; paid={'paid':True,'answered':True}
    patterns=list(p.directions());rid=[dict(case={'id':1,'role':'difficult wing'},eligible=True,
          arms={'zero':fail,'p0':paid,'m0':fail,'p1':fail,'m1':fail,'p2':fail,'m2':fail}),
         dict(case={'id':2,'role':'paid routine'},eligible=True,
          arms={'zero':paid,'p0':fail,'m0':paid,'p1':paid,'m1':paid,'p2':paid,'m2':paid})]
    w,log,earned,go=suite.freeze_policy(rid,.35,patterns)
    assert not go and not earned and not np.any(w) and log[0]['routine_regression']
