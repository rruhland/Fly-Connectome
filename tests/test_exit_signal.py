import numpy as np
from scripts.continual import exit_signal as s


def test_only_first_outgoing():
    packet = [0.,-1.,1.,-.5,4.,1.5]
    t,f = s.observe(dict(outgoing=[[1,None],[3,packet],[4,[0.]*6]]))
    assert t==3 and f==s.project(packet)
    assert f[0]<0 and f[1]>0 and f[2]>.9325
    assert s.observe({})==(None,None)


def test_separation_and_public_measurement_counts():
    out = s.report()
    saved = s._read(s.ROOT/'results.json')
    for k in ('panels','capture','pins','passed'):
        assert saved[k]==out[k]
    assert out['passed']
    for r in out['panels'].values():
        assert r['total']['matched']==r['total']['n']
        assert r['total']['miss_readings'][0]==0
        assert 'miss' not in r['groups']['first']['classes']
