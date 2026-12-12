import numpy as np
from scripts.experimental import tt685_effect_reflex as T


def test_effect_inverse_learned_from_faults_cancels_departure():
    rng = np.random.default_rng(685)
    rows = []
    for i in range(200):
        s = rng.normal(size=15)
        trials = [dict(v=[0.,4.,2.],legal=False)]
        for p in T.probe(i):
            trials.append(dict(v=[s[0]+p[0],4.,2.],legal=False))
        rows.append(dict(state=s,i=i,results=trials))
    a,n = T.matrices(rows,"v")
    assert n==600
    assert -.99<a[0,0]<-.90
    assert np.max(abs(a[1:]))<.01


def test_motor_pulses_and_no_change_on_identical_body():
    m = dict(body=np.ones((10,15)),flight=-np.ones((10,15)))
    assert not T.predict(m,np.zeros(15)).any()
    u = T.predict(m,np.ones(15))
    np.testing.assert_array_equal(u[2],-u[3])
    assert np.max(abs(u))==2.
    d = T.perturb(np.arange(10))
    assert d.shape==(1,10,5)
    np.testing.assert_array_equal(d[0,2],np.arange(5))
    np.testing.assert_array_equal(d[0,3],np.arange(5,10))
    assert not d[0,6:].any()


def test_loss_counts_missing_departures():
    assert T.err([0.,4.,2.],None)==3.
    assert T.err([0.,4.,2.],[0.,1.,1.])==3.
