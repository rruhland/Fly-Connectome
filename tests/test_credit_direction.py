import numpy as np
from scripts.continual import credit_direction as method


def test_information_matches_covariance_solve():
    rng = np.random.default_rng(361)
    x,y = rng.normal(size=(4,2)),rng.normal(size=4)
    for z in (np.zeros(4),rng.normal(size=4),rng.normal(size=4)*20):
        a,b = method.information(x,y,z)
        covariance = np.eye(4)+np.outer(z,z)
        np.testing.assert_allclose(a,x.T@np.linalg.solve(covariance,x))
        np.testing.assert_allclose(b,x.T@np.linalg.solve(covariance,y))
        assert np.linalg.eigvalsh(a).min()>0


def test_independent_component_keeps_full_weight():
    x = np.eye(4)[:,:2]
    y = np.array([1.,1.,0.,0.])
    a,b = method.information(x,y,np.array([10.,0.,0.,0.]))
    assert b[1]==1 and a[1,1]==1 and 0<b[0]<.01


def test_all_native_results():
    from scripts.continual import credit_direction_score as score
    assert score.report()==method._read(method.ROOT/'results.json')
