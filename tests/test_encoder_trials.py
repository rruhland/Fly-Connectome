import numpy as np
from scripts.continual.encoder_trials_score import learner,report,ROOT,_read


def test_encoder_fit_uses_commands_and_samples_only():
    fit = learner.Fit()
    u = learner.probes()
    q = np.zeros((len(u),2,3))
    q[:,1] = u[:,-1]*.08
    q[-1] = np.nan
    assert fit.observe(u,q)==len(u)-1
    assert np.isfinite(fit.response()).all()
    assert not np.any(fit.response()[:-3])
    assert np.abs(learner.inverse(fit.response())).max()<=.400000001


def test_no_overlap_and_movement_stop():
    r = report()
    assert not set(r['practice'])&set(r['evaluation'])
    assert r==_read(ROOT/'results.json') and not any(r['passed'].values())
