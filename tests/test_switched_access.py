import numpy as np
from scripts.continual import switched_access_score as s


def test_indexing_multiple_drives_per_arrival():
    mask = np.array([True,True,False])
    raw = s.availability([0,0,0,1,2],[0,0,1,0,2],[True,False,True,False,True],3)
    check = s.comparison(mask,np.array([False,True,False]),raw)
    assert check['teacher']==[1,1,0,1]
    assert check['gained']==[1,1,0,1]
    assert check['lost']==[1,1,1,1]
    assert check['additions']==[0]


def test_twist_moves_normal_and_length_moves_center():
    from scripts.experimental import tt1065_rotary_transfer as body
    q = np.zeros((2,5))
    q[1,-1] = .11
    arm = body.Arm()
    old = arm.pose(q)
    s.a.adapt(arm,.11)
    new = arm.pose(q)
    np.testing.assert_allclose(new[0,3:],old[1,3:],atol=1.e-10)
    np.testing.assert_allclose(new[:,:3]-old[:,:3],np.tile(s.a.early.b.stand.DELTA+[0.,.006,0.],(2,1)),atol=1.e-10)


def test_earned_replies_and_hold():
    r = s.report()
    assert r==s._read(s.ROOT/'results.json')
    assert r['groups']['all']['legal']['old']==18
    assert r['groups']['shallow']['n']==29
    late = next(q for q in r['cases'] if q['index']==[0,0,3,0,4])
    assert late['outcome']=='legal'
