import json
import numpy as np
from scripts.continual import grip_pivot as study
from scripts.continual.flight_lessons_score import load


def test_pivot_projection_sign_and_length():
    assert study.displacement(30.,0.)==(0.,0.)
    u,v = study.displacement(2.,.092)
    assert u>0 and v>0
    assert study.displacement(-2.,.092)==(u,-v)
    np.testing.assert_allclose(np.hypot(.092-u,v),.092)


def test_pairs_and_recall_scores():
    d = load(study.ROOT/'results.json',set())
    original = json.loads(study.prior.MODEL.read_text())
    model = study.train(json.loads(study.SOURCE.read_text())['training'])
    np.testing.assert_allclose(model['slope'],d['model']['slope'])
    assert study.probability(model,np.zeros(6))>.5
    assert study.grade(d['model'],original,d['rows'])==d['result']
