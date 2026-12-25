import numpy as np
from scripts.continual import tool_modes as study


def test_identification_and_shift_invariance():
    ticks = np.arange(70)/30
    z = 12*np.sin(ticks*15)
    stamp = ticks[4:]
    def marks(offset):
        t = stamp-.04
        y = np.interp(t,ticks,z)+.6*study.signal(ticks,z,t,15.,3.75)
        return [[s+offset,[300.,320.-v,76.]] for s,v in zip(stamp,y,strict=True)]
    a = study.identify((ticks,z,marks(0)),40)
    b = study.identify((ticks+20,z+20,marks(20)),40)
    assert a['w']==b['w']==15 and a['d']==b['d']==3.75
    np.testing.assert_allclose([a['gain'],b['gain']],.6,atol=.01)
    assert study.identify((ticks,z,[]),40)['gain']==0


def test_both_panels_retain_all_later_releases():
    d = study.load(study.ROOT/'results.json',set())
    for v in d['panels'].values():
        assert all(len(r['data'])==11 for r in v['data'])
        assert all(x==v[k] for k,x in study.grade(v['data']).items())
