import numpy as np
from scripts.continual import flight_restoration as study


def test_opposite_signs_need_a_common_choice():
    a = np.zeros((2,len(study.OPTIONS)),bool)
    a[0,13:16] = True
    a[1,12:15] = True
    s = study.summarize(a,np.zeros(2,bool))
    assert s['possible']==2 and s['three']==1
    assert s['common']==2 and s['setting']==(4,12)


def test_recovery_preserves_all_earlier_movement():
    p = np.zeros(142)
    p[111:114] = -16
    r = dict(params=p,length=22)
    u = np.tile(p[110:115],(30,1)).astype(int)
    u[2:,1:4] += 6
    v = study.recover(r,u,3)
    np.testing.assert_array_equal(v[0],u)
    assert (v[:,:3]==u[:3]).all()
    assert (v[:,22:]==v[:,21:22]).all()
    assert np.max(abs(np.diff(v,axis=1)))<=8
