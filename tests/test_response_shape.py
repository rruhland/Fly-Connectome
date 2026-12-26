from copy import deepcopy
import json

import numpy as np

from scripts.continual import arm_cycle_score, response_shape as fit, lift_cycle as cycle
from scripts.continual.desk_cameras import Flex


def test_response_interpolation_and_future_independence():
    u = np.random.default_rng(1271).uniform(-1,1,(40,3))
    w = np.array(json.loads(fit.BASE.read_text())['gain'])
    pred = fit.predict(fit.basis(u),w)
    np.testing.assert_allclose(pred,arm_cycle_score.curve(u,False,w),atol=1.e-12)
    u[10:] = 1.
    np.testing.assert_allclose(pred[:11],fit.predict(fit.basis(u),w)[:11],atol=1.e-12)
    clock = np.arange(len(u))*1000/30
    shifted = fit.basis(u,clock,clock+7,shift=1000/30)
    np.testing.assert_allclose(fit.predict(shifted,w)[1:11],pred[:10],atol=1.e-12)


def test_fitted_channel_and_late_knots():
    d = json.loads(cycle.FIT.read_text())
    w = np.array(d['fits']['original'])
    diff = np.array(d['fits']['elbow'])-w
    assert np.all(diff[1,:4]) and not diff[[0,2]].any() and not diff[:,4:].any()
    assert [r['id'] for r in d['rows']]==list(map(str,range(51,59)))
    for r in d['rows']:
        assert r['scores']['original']['first']['n']==5


def test_local_surface_velocity_from_forward_integration():
    rng = np.random.default_rng(1273)
    w = np.array(json.loads(cycle.FIT.read_text())['fits']['elbow'])
    phases = (np.arange(-10,30)+.5)/20
    for g,n,y in [(0,6,-.06),(1,9,.06),(2,10,.06),(3,12,0.)]:
        modes = cycle.setup.TOOLS['abcd'[g]]
        u = rng.uniform(-.3,.3,(n,3))
        v = w[[1,0,2]] if g%2 else w
        pitch,speed = cycle.kernel(n,phases,v,modes,y)
        coeff = np.diff(v,axis=1,prepend=0.).T
        def angle(k):
            return (coeff*u[(k-np.arange(len(coeff)))%n]).sum(axis=0)
        springs = [(Flex(a,b),c) for a,b,c in modes]
        for k in range(-460,1):
            q = angle(k-1)
            dq = angle(k)-q
            base = 30*dq@fit.LEVER*.001
            for j in np.where(np.floor(phases-.96)==k)[0]:
                t = phases[j]-.96-k
                velocity = base
                for mode,gain in deepcopy(springs):
                    mode.advance(t/30,base)
                    velocity += gain*(mode.speed-base)
                # Rigid rotation of a point at signed distance y from the center.
                eps = 1.e-6
                velocity -= y*np.sin(np.deg2rad(dq.sum()*eps))*30/eps
                assert abs(pitch[j]@u.ravel()-(q+t*dq).sum())<1.e-9
                assert abs(speed[j]@u.ravel()-velocity)<1.e-9
            for mode,_ in springs:
                mode.advance(1/30,base)
