import numpy as np
from scripts.continual import motion_tempo as speed


def test_clock():
    for T in (15.,24.6,32.1):
        for p,d in speed.SETTINGS:
            x = np.array([0.,T-.000001,T,T+1.])
            y = speed.phase(x,T,p,d)
            np.testing.assert_allclose(y[[0,2,3]],[0.,T+d,T+d+p],atol=1.e-10)
            assert abs((y[2]-y[1])*1.e6-p)<1.e-6
            assert np.all(np.diff(speed.phase(np.arange(47),T,p,d))>0.)


def test_integral_and_no_change():
    u = np.random.default_rng(420).uniform(-.1,.1,(46,5))
    assert np.array_equal(speed.tempo(u,30.,1.,0.),u)
    for p in (.5,1.5):
        v = speed.tempo(u,30.,p,0.)
        np.testing.assert_allclose(u[:30].sum(0),v[:30].sum(0))
