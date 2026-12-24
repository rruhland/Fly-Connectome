import json
import numpy as np
from scripts.continual import mount_recall as study
from scripts.continual.flight_lessons_score import load


def test_cl980_no_feedback_on_a_new_lens():
    m = json.loads(study.MODEL.read_text())
    x = [.3,200.,100.,150.,90.,-7.]
    lessons = [(x,1.25)]
    assert study.estimate(m,lessons,x,'recall')==1.25
    assert study.estimate(m,lessons,None,'recall')==0
    moved = [*x[:2],400.,*x[3:]]
    assert study.estimate(m,lessons,moved,'recall')==study.estimate(m,[],moved,'fixed')


def test_build_cl980_and_grade():
    d = load(study.ROOT/'results.json',set())
    m = json.loads(study.MODEL.read_text())
    trained = study.train(d['training'],m['fallback'])
    for k,v in m.items():
        np.testing.assert_allclose(trained[k],v,atol=1e-10,rtol=0)
    assert len(d['training'])==120 and len(d['results'])==24
    assert all(d[k]==v for k,v in study.grade(m,d['results']).items())
