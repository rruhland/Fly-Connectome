import numpy as np
from scripts.continual import continual_arrival as actor, continual_arrival_score as score


def test_feedback_is_immediate_and_selective():
    f = np.zeros(6)
    design = np.eye(6)[:,[1,2]]
    outcome = np.arange(6.)
    for role in actor.ROLES:
        stream = actor.Stream(role)
        original = stream.read(f,design)[0]
        stream.write(f,design,outcome,False)
        updated = stream.read(f,design)[0]
        assert np.array_equal(original,updated)==(role in ('reset','middle','wins'))


def test_continual_audit():
    assert score.report()==score._read(score.ROOT/'results.json')
