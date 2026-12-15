import numpy as np
from scripts.continual import earned_access_score as s


def test_windows_collapse_repeated_successes():
    w = s.a.window(np.array([-1.,-.9,0.,.999,1.]))
    assert w.tolist()==[0,1,1,1,2]
    x = s.count([0,0,0,1,1],w,[True,True,True,False,False])
    assert x[0].tolist()==[True,True,False,True]
    assert not x[1:].any()


def test_teacher_has_early_coverage_on_both_archives():
    d = s.report()
    assert d==s._read(s.ROOT/'results.json')
    assert d['advance'] and not d['extended']
    assert d['groups']['shallow']['stable']['teacher']==[11,7,3,11]
    assert d['groups']['all']['stable']['lost']==[1,1,6,0]
    assert all(d['groups'][g+'_shallow']['stable']['added'][0]==4 for g in ('cl048','cl064'))
