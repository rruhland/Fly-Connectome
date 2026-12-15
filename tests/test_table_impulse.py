import numpy as np
from scripts.continual import table_impulse as j,table_impulse_score as s


def test_moving_normal_recovery_without_outcome():
    class Arm:
        def pose(self,q):
            return np.tile([0.,0.,0.,0.,1.,0.],(len(np.atleast_2d(q)),1))
        def tangent(self,q):
            t = np.zeros((6,5))
            t[3,4] = 1.
            return t
    ticks = [dict(q=np.zeros(6),x=[.01,y,0.,0.,-3.,0.]) for y in [.08,.03,-.02]]
    data = (Arm(),np.zeros(3),ticks,10)
    assert j.observe(*data,[])['estimate'] is None
    r = j.observe(*data,[(14,[0.,0.,0.,.6,3.,0.])])
    assert abs(r['estimate']-np.arctan(.1))<1.e-10


def test_measurement_and_availability():
    d = s.report()
    assert d==s._read(s.ROOT/'results.json')
    assert d['criteria']==dict(sensor=True,first=False,four=True)
    assert d['groups']['stay']['first']['values'][0]==0
    assert d['groups']['drive']['all']['hits']==0
