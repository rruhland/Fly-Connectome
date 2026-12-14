import numpy as np
from scripts.continual import gain_report as r

g = r.g


def test_lead_uses_measured_motion_and_actual_reference():
    # Aim at 0.5, moving toward it by .05. Two-tick extrapolation reaches .4.
    np.testing.assert_allclose(g.step(.5,.3,.25,.46,.1,.2,2.), .6)
    np.testing.assert_allclose(g.step(.5,.3,.25,.46,.1,.2,0.), .8)
    assert g.step(-1.,.3,.25,.46,.1,.2,2.) == -.8


def test_rehearsal_choice_prefers_retention_before_alignment():
    y = np.zeros((25,len(g.OPTIONS)),bool)
    y[:5,0] = y[3:10,1] = y[:7,2] = True
    err = np.zeros_like(y,dtype=float)
    err[:,2] = 10.
    assert r.choose(y,err) == 2
    y[:7,3] = True
    assert r.choose(y,err) == 3


def test_archived_gains_and_public_reissue():
    d = r.report()
    assert d == r.read(g.ROOT/'results.json')
    assert d['scores']['held']['nominal']['off'] == 14
    assert d['scores']['held']['n']==36 and d['scores']['fast']['n']==17
    assert d['commands']>=61*20*12 and d['max_error']<1.e-9
