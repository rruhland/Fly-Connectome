import numpy as np
from scripts.continual.lateral_mount import registered
from scripts.continual.lateral_mount_score import report


def test_registration_is_only_horizontal():
    t = dict(x=[.125,.5,1.,3.,-4.,5.])
    w = dict(ticks=[t,dict(x=None)],pre=[t])
    v = registered(w,.045)
    assert v['ticks'][-1]['x'] is None and t['x'][0]==.125
    for k in ('ticks','pre'):
        np.testing.assert_array_equal(v[k][0]['x'],[.08,*t['x'][1:]])


def test_native_labels_and_placements():
    r = report()
    assert [g['different'] for g in r['groups']]==[23,6,8]
    assert not r['passed']
