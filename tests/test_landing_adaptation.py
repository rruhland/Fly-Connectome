import numpy as np
from scripts.continual import landing_score as s
from scripts.continual.landing_adaptation import Aim


def test_analog_response_and_isolated_fast_update():
    x = np.array([0.,1.05,.2,0.,-4.,0.])
    for role in ('carry','wins','faults','frozen'):
        p = Aim(role)
        for a in [-1,0,1]*5:
            p.fit(x,a,.30*a)
        np.testing.assert_allclose(p.predict(x),[0.,.30],atol=.02)
        assert p.choose(x,1)==1
        gram = p.gram.copy()
        p.feedback(x,1,np.nan,True)
        assert p.bias==0.
        p.feedback(x,1,.60,False)
        assert p.choose(x,1)==(0 if role in ('carry','faults') else 1)
        np.testing.assert_array_equal(p.gram,gram)


def test_chosen_observation_cannot_change_earlier_or_current_move():
    n = 40
    d = dict(forecast=np.tile([0,1.05,.2,0,-4.,0],(n,1)),
             signal=np.zeros((n,5,2)),landing=np.ones((n,5,3)),outcome=np.ones((n,3,5),bool))
    d['signal'][:,:,1] = .30*np.array(s.DOSES)
    def run():
        return s.play(d,np.arange(n),[-1,1]*8,'carry',1,1)
    old = run()
    d['signal'][16,s.DOSES.index(0),1] = -1.
    np.testing.assert_array_equal(old,run())
    d['signal'][16,s.DOSES.index(2),1] = -.6
    new = run()
    np.testing.assert_array_equal(new[0],old[0])
    assert old[1,0]!=new[1,0]


def test_measurements_and_trajectories():
    d,proof = s.source.load()
    assert proof==s._read(s.source.ROOT/'results.json')
    out,trace = s.evaluate(d)
    saved = s._read(s.ROOT/'results.json')
    assert all(saved[k]==v for k,v in out.items())
    assert all(s.digest(k)==v for k,v in saved['pins'].items())
    with np.load(s.ROOT/'choices.npz') as f:
        np.testing.assert_array_equal(trace,f['trace'])
    assert trace.shape==(2,12,3,2,len(s.ROLES),24,len(s.COLUMNS))
    np.testing.assert_array_equal(trace[...,s.ROLES.index('frozen'),:,5],0.)
