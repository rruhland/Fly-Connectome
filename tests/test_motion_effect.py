import numpy as np
from scripts.continual import motion_effect as effect,interval_limit_score as interval


def test_classification_ignores_small_ambiguous_responses():
    a = np.array([0,.00001,.001,.006])
    assert effect.auc(a,a)==1.
    assert effect.auc(a,-a)==0.
    assert effect.auc(a,np.zeros_like(a))==.5
    assert effect.auc(a[:2],a[:2]) is None


def test_impact_interpolation_and_common_history():
    x = np.zeros((1,2,8,6))
    x[...,4] = 1.
    x[...,0] = np.arange(8)/60
    x[0,1,4:,0] += .02
    obs = interval.measure(x,np.array([[3.5,4.5]]))
    np.testing.assert_allclose(obs['secant']['center'][0,:,0],[3.5/60,4.5/60+.02])
    np.testing.assert_allclose(obs['common']['speed'][0,:,0],1.)
    np.testing.assert_allclose(obs['past']['speed'][0,:,0],[1.,2.2])


def test_measured_path_and_forecast_are_distinct():
    first = effect.report()
    second = interval.report()
    assert first['passed']==dict(actual=[],common=[])
    assert [p['n'] for p in second['groups']]==[137,87]
    assert second['forecast'] and second['secant']
