import numpy as np

from scripts.experimental import tt236_bumpless_handoff as gap


def ball(y, vy):
    return np.array([0., y, 1.1, .15, vy, .24])


def test_pair_needs_distinct_compatible_fresh_fits():
    check = gap.Inward()
    dt = gap.prep.DT
    assert not check.update(20,ball(.95,-2.0),20*dt)
    assert not check.update(21,ball(.91,-2.0),20*dt)
    assert not check.update(22,ball(.87,-4.0),22*dt)
    assert check.update(24,ball(.74,-4.1),24*dt)
    assert check.agreed == 24


def test_gap_projection_has_no_effect_on_orthogonal_input_or_late_plan():
    dt = gap.prep.DT
    flow=gap.Bridge([0.,0.,.476,-1.,0.],.22,np.zeros(6))
    q=np.zeros(6)
    ref=np.array([.10,.12,.08,-.17,.2,.03])
    goal=np.array([.00,-.1,.00,.00,.1,.07])
    flow.step(4,ball(.60,3.),4*dt,q,ref,goal,False)
    flow.step(6,ball(.72,3.),6*dt,q,ref,goal,False)
    out=flow.step(8,ball(.84,-2.),8*dt,q,ref,goal,False)
    assert not np.array_equal(out,goal)
    assert np.array_equal(out[[0,1,4,5]],goal[[0,1,4,5]])
    assert abs((out[:5]-ref[:5]) @ flow.unit) < 1e-12
    assert np.array_equal(flow.step(10,ball(.78,-2.1),10*dt,q,ref,goal,False),goal)
    assert flow.receipts[0]['bridge']['released']['reason']=='two_fit'


def test_leased_plan_prevents_bridge():
    dt=gap.prep.DT
    flow=gap.Bridge([0.,0.,.476,-1.,0.],.22,np.zeros(6))
    q=np.zeros(6)
    ref=np.array([.10,.12,.08,-.17,.2,.03])
    goal=np.zeros(6)
    flow.step(4,ball(.60,3.),4*dt,q,ref,goal,False)
    flow.step(6,ball(.72,3.),6*dt,q,ref,goal,False)
    assert np.array_equal(flow.step(8,ball(.84,-2.),8*dt,q,ref,goal,True),goal)
    assert not flow.receipts[0]['bridge']['changes']
    assert flow.receipts[0]['bridge']['released']['reason']=='lease'
