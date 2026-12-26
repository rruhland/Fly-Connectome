import json

import numpy as np
from scripts.continual import exchange_effect as effect, drift_window


def test_regrip_preserves_flex_and_wrist_direction():
    for row in json.loads(effect.DATA.read_text())['rows']:
        if 'params' not in row:
            continue
        p = np.array(row['params'])
        q = effect.regrip(p,-.073)
        assert q[108]==-.073
        np.testing.assert_allclose(np.linalg.norm(q[121:124]),1,atol=1.e-12)
        np.testing.assert_allclose(np.arcsin(q[122])-q[108],np.arcsin(p[122])-p[108],atol=1.e-12)
        np.testing.assert_allclose((q[126]-q[127])/q[123],(p[126]-p[127])/p[123],atol=1.e-12)
        np.testing.assert_allclose(effect.regrip(q,p[108]),p,atol=1.e-12,rtol=0)


def test_powered_contacts_must_be_consecutive_after_the_drop():
    h = np.ones((4,3,4))
    h[0,0,:] = 0
    h[1,1,0] = .05
    h[2,2,1] = .0449
    h[3,1,1] = .045
    assert effect.count(h)['runs']==[2,0,1,2]


def test_timing_uses_first_visible_rise_after_descent_and_current_drift_only():
    def frame(v,vy=None):
        return dict(obs=dict(samples=[None,dict(vz=v)],drift=dict(vy=vy)))
    seq = [frame(.6),frame(None),frame(-.4),frame(.05),frame(.3),frame(None,0.),frame(.4,.4)]
    assert drift_window.times(seq[:4])==dict(start=0,up=None,drift=None)
    assert drift_window.times(seq)==dict(start=0,up=4,drift=5)
