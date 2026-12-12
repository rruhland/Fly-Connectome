import numpy as np
from scripts.experimental import tt749_next_path as P
from scripts.experimental import tt750_signed_height as H
from scripts.experimental import tt751_rim_transfer as V


def test_flight_and_posture_cross_separates_effects():
    a = [dict(x=[1],q=[2],ref=[3])]
    b = [dict(x=[4],q=[5],ref=[6])]
    assert P.cross(a,b)==[dict(x=[1],q=[5],ref=[6])]
    values = np.tile([[False,False],[True,True]],(4,1,1))
    rows = [dict(stock=[False,True])]*4
    s = P.effects(rows,values)
    assert s['ball']==dict(net=4.,plus=1,minus=0)
    assert s['body']['net']==0 and s['switched_body']==0
    t = P.effects(rows,values.transpose(0,2,1))
    assert t['body']==s['ball'] and t['ball']==s['body']


def test_impulse_matches_direct_forward_recursion():
    with np.load(H.MODEL) as f:
        w = f['w']
        response = f['response']
    with np.load(H.F.MODEL) as f:
        gain = f['gain']
    stride = H.M.D.prior.limits()[0]
    s = np.zeros(15)
    u = np.random.default_rng(42).normal(size=(10,5))
    got = response@u.ravel()
    np.testing.assert_array_equal(got[0],s[:5])
    for j,d in enumerate(u):
        dr = (d-gain@s)*stride[:5]
        dq = np.r_[s,dr]@w
        s = np.r_[s[:5]+dq,dq,s[10:]+dr-dq]
        np.testing.assert_allclose(got[j+1],s[:5],atol=1.e-12)


def test_ball_center_and_surface_height_are_distinct_and_absent_if_missed():
    row = dict(kind='contact',side=1,step=20,ball=[0,0,.91],location=[0,0,.94],racket=[0,0,1.])
    events = [dict(row,step=10,ball=[0,0,1.]),dict(row,side=-1),row]
    np.testing.assert_allclose(V.contact(events,19),[-.09,-.06])
    assert V.contact(events,21)==[None,None]
    assert H.height(events,19)==V.contact(events,19)[1]


def test_box_allocation_beats_globally_shrunk_solution_at_same_cap():
    from scripts.experimental import tt752_bounded_response as L
    rng = np.random.default_rng(752)
    m = rng.normal(size=(18,50))*.004
    b = rng.normal(size=18)*.025
    u = np.linalg.solve(m.T@m+.003**2*np.eye(50),m.T@b)
    scaled = u/max(1.,abs(u).max()/.4)
    limited = L.bounded(m,b)
    def loss(x):
        return np.sum((m@x-b)**2)+.003**2*np.sum(x*x)
    assert np.max(np.abs(limited))<=.400000001
    assert loss(limited)<loss(scaled)


def test_no_motion_requested_for_zero_pose_error():
    from scripts.experimental import tt752_bounded_response as L
    np.testing.assert_array_equal(L.bounded(np.eye(50),np.zeros(50)),np.zeros(50))
