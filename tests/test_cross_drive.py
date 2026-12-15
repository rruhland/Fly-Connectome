import numpy as np
from scripts.continual import cross_drive as c,cross_drive_score as s


def test_reflection_changes_displacement_sign_in_world_frame():
    class Model:
        @staticmethod
        def tangent(q):
            return np.eye(6,5)
    x = np.array([-.1,.8])
    q = np.zeros(5)
    np.testing.assert_array_equal(c.adjust(Model,q,x,[.1,.8]),q)
    a = c.adjust(Model,q,x,[.3,1.2])
    b = c.adjust(Model,q,x,[-.3,1.2])
    assert a[0]==-b[0]>0 and a[2]==b[2]==.25


def test_cross_panel_evaluation_excludes_self_replays():
    d = s.report()
    assert d==s._read(s.ROOT/'results.json')
    assert d['controls']==24 and d['paired']==492
    stable = d['outcomes']['stable']
    assert stable['raw']['shared']==[20,38,40]
    assert stable['adjusted']['shared']==[20]
    for k in stable.values():
        assert not k['pool']
        for mode in ('nearest','higher'):
            m = k['methods'][mode]
            assert not m['advance']
            for r in m['groups'].values():
                assert r['original']+len(r['gained'])-len(r['lost'])==r['wins']
