import numpy as np
from scripts.continual import flight_screen as s
m = s.m


def test_physics_reference_with_and_without_rebound():
    x = [.1, -.5, 1., .2, -4., 1.]
    t = .75/4
    pred, b = m.project(x, 0.)
    assert b is None
    np.testing.assert_allclose(pred, [.1+.2*t,1+t-4.905*t*t,4*t])
    x[-1] = -2.
    pred, b = m.project(x, 0.)
    tb = (np.sqrt(4+19.62*.22)-2)/9.81
    rest = (t-tb)/.88
    np.testing.assert_allclose(b, tb)
    np.testing.assert_allclose(pred, [.1+.2*t,.78+.87*(2+9.81*tb)*rest-4.905*rest**2,4*(tb+rest)])


def test_recursive_fit_matches_ridge_and_requires_feedback():
    rng = np.random.default_rng(157)
    x,y = rng.normal(size=(48,14)), rng.normal(size=(48,3))
    state = m.Residual(14)
    for i,(q,t) in enumerate(zip(x,y)):
        np.testing.assert_allclose(state.predict(q), q@np.linalg.solve(
            x[:i].T@x[:i]+np.eye(14), x[:i].T@y[:i]),atol=1e-12)
        state.observe(q,t)


def test_held_trajectories_scored_with_original_clocks():
    rec = s.report()
    assert rec == s.read(s.ROOT/'results.json')
    assert rec['advance'] and not rec['updates']
    for i,(r,native) in enumerate(zip(rec['rows'],s.read(s.ROOT/'referee.json')['rows'],strict=True)):
        assert r['trained']['carry'] == 61+i and r['trained']['cold'] == i
        assert r['trained']['frozen'] == 61
        if r['leg']==1:
            assert r['trained']['reset'] == 0
        assert r['trained']['wins']+r['trained']['faults'] == 61+i
        seq=native['track']
        np.testing.assert_allclose(m.crossing(*seq[-2:],len(seq)-1),r['native'])
    assert len(rec['rows'])==36 and rec['scores']['native']['groups']['fast']['n']==17
