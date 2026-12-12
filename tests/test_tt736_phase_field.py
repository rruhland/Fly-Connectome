import numpy as np
from scripts.experimental import tt736_phase_field as P


def test_crossing_is_remaining_time_and_ballistic_intercept():
    x = np.array([.1,-1.,1.,.35,-3.5,1.2])
    y = x.copy()
    dt = .05
    y[:3] += x[3:]*dt
    y[2] -= 4.905*dt**2
    y[5] -= 9.81*dt
    a,b = P.project(np.stack([x,y]))
    np.testing.assert_allclose(a-b,[3.,0,0,0,0,0],atol=1.e-11)


def test_fractional_teacher_clock_and_endpoint_bounds():
    v = np.array([[[0.],[1.],[2.]],[[6.],[8.],[10.]]])
    x = P.sample(v,np.array([[-1.,.5,3.],[.2,1.,1.25]]))
    np.testing.assert_allclose(x[:,:,0],[[0.,.5,2.],[6.4,8.,8.5]])
