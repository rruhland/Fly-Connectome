import numpy as np
from scripts.continual import contact_warning as signal,feasible_impact_score as fit
from scripts.continual import posture_access_score as access,outbound_recovery_score as live


def test_forecast_refresh_requires_observed_reversal():
    initial = np.ones(6)
    x = [.1,-.7,1.,0.,-3.,-1.]
    y = [.1,-1.,.9,0.,-2.7,1.]
    assert signal.refresh([None,x],initial)[0] is initial
    assert signal.refresh([None,y],initial)[0] is initial
    f,t = signal.refresh([None,x,y,None],initial)
    assert t==2 and f[2]>2/60


def test_clipped_reach_respects_each_bound():
    q = np.zeros(5)
    limits = np.array([[.1]*5,[-1.]*5,[1.]*5])
    trial = signal.feasible(np.ones(5)*2,np.full(5,.4),q,4,limits)
    np.testing.assert_allclose(trial,np.full(5,.32))
    np.testing.assert_allclose(signal.feasible(np.ones(5)*2,q,q,20,limits),np.ones(5))


def test_all_predictions_rebuilt():
    d = signal.report()
    old = signal._read(signal.ROOT/'results.json')
    d.pop('cpu')
    old.pop('cpu')
    assert d==old


def test_teacher_and_candidates():
    for m in (fit,access):
        assert m.report()==m._read(m.ROOT/'results.json')


def test_disk_table_overlap():
    sink = access.job.sink
    assert sink(np.array([0.,-1.5,.7]),np.array([0.,1.,0.]))==0.
    np.testing.assert_allclose(sink(np.array([0.,-1.,.80]),np.array([0.,1.,0.])),.036)
    assert sink(np.array([0.,-1.,.80]),np.array([0.,0.,1.]))==0.


def test_games_and_independent_scores():
    assert live.report()==live._read(live.ROOT/'results.json')
