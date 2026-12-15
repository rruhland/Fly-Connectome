import numpy as np
from scripts.continual import motion_response as m, motion_score as score


def test_adjust_preserves_feasible_base_and_limits():
    u = np.zeros((32,5))
    u[:10] = .6
    ref = np.zeros(5)
    limits = np.tile(np.array([.1,-.9,.9])[:,None],(1,5))
    edits = np.arange(3)[:,None]*np.ones((1,15))*.5
    tapes = m.adjust(u,ref,limits,18,edits)
    np.testing.assert_allclose(tapes[0],u,atol=1.e-12)
    assert np.abs(tapes).max()<=.8
    positions = np.cumsum(tapes,axis=1)*.1
    assert np.abs(positions).max()<=.9+1.e-12
    np.testing.assert_allclose(positions[-1,-1],.9)


def test_inverse_sign_saturation_and_missing():
    obs = np.zeros((30,7))
    obs[0,0],obs[15,0] = .2,-.2
    goal = np.array([.1,0.,0.])
    assert .099<m.solve(obs,goal)[0]<.1
    assert m.solve(obs,-10*goal)[0]==-.5
    obs[15] = np.nan
    np.testing.assert_array_equal(m.solve(obs,goal),np.zeros(15))
    np.testing.assert_array_equal(m.solve(obs*np.nan,goal),np.zeros(15))


def test_response_replay():
    d = score.report()
    assert d==m._read(m.ROOT/'results.json')
    rows = m._read(m.feedback.ROOT/'results.json')['groups']['stand']
    assert [(c['hit'],c['win']) for c in d['controls']]==[(r['contact'],r['won']) for r in rows]
    assert d['missing']==0 and not d['advance']
    assert np.isfinite(d['degrees']).all()
    assert d['results']['inverse']['hit']==2
    assert d['results']['inverse']['legal']==0
