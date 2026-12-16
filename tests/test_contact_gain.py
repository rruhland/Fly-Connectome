import numpy as np
from scripts.continual import contact_gain as model,contact_gain_score as score


def test_updates_preserve_probability_and_first_evidence():
    observer = model.Observer()
    previous = observer.read()['bank']
    observer.write(2.,3.)
    first = observer.read()['first']
    assert first<previous
    observer.write(2.,4.)
    assert first==observer.read()['first']<observer.read()['bank']
    np.testing.assert_allclose(observer.p.sum(),1.)


def test_reissue_optical_detection_and_scoring():
    observed = score.report()
    logged = score._read(score.ROOT/'results.json')
    for r in (observed,logged):
        assert r.pop('cpu')>0
    assert observed==logged
