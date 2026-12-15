from scripts.continual import option_score as score,stroke_options as policy
import numpy as np


def test_top_demos():
    m = score.trial.motor.Motor(False)
    p = m.params
    f = p['forecast'][0]
    x = np.zeros(10)
    ids = policy.ranked(p,f,x)
    assert len(set(p['source'][ids]))==5
    a,j = policy.path.issue(p,f,x,'metric',40)
    assert ids[0]==j
    np.testing.assert_array_equal(a,policy.motion(p,j,f,x,40))


def test_report():
    assert score.report()==score._read(score.ROOT/'results.json')
