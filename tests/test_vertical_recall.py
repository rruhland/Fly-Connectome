import numpy as np
from scripts.continual import vertical_recall as j


def test_difference_uses_each_current_position():
    class Arm:
        @staticmethod
        def pose(q):
            return q
    start = np.array([[1.,2.,3.,4.,5.],[6.,7.,8.,9.,10.]])
    end = start[:,None]+np.array([.001,-.002])[None,:,None]
    np.testing.assert_allclose(j.physical(Arm,start,end),[[60,-120],[60,-120]])


def test_recall_stops_on_one_panel():
    a,b = j.report(),j._read(j.ROOT/'results.json')
    for d in (a,b):
        d.pop('cpu')
        assert not d['advance'] and d['panels']['twist']['advance']
        assert not d['panels']['shift']['advance']
        assert not any(p['strict_first5'] for p in d['panels'].values())
    assert a==b
