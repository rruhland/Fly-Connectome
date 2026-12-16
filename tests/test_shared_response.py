import numpy as np
from scripts.continual import shared_response as learner,shared_response_score as score


def test_response_uses_completed_transitions_only():
    z = np.zeros(5)
    x = learner.features(z,z,z,z,z+.02,False)
    model = learner.Response()
    assert not model.predict(x).any()
    model.observe(x,z+.01)
    np.testing.assert_allclose(model.predict(x),z+.01,atol=.0005)
    np.testing.assert_allclose(model.cov,model.cov.T,atol=1e-12)


def test_reissue_response_screen():
    actual = score.report()
    logged = score._read(score.ROOT/'results.json')
    for d in (actual,logged):
        for k in ('cpu','step_p99_us'):
            assert d.pop(k)>0
    assert actual==logged
