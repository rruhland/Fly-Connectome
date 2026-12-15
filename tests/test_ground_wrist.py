import numpy as np
from scripts.continual import ground_score as old,edge_score as score


def test_evidence_belongs_to_nearby_images():
    practice = old.tool.Practice(np.zeros((2,6)),np.zeros((2,5)))
    m = old.learner.Memory(practice,'cold')
    m.write(0.,np.zeros(6),0,-1)
    m.write(1.,np.zeros(6),0,1)
    assert m.read(0.)[1]>m.read(0.)[2] and m.read(1.)[2]>m.read(1.)[1]
    np.testing.assert_allclose(m.read(np.nan),np.full(3,1/3.))


def test_no_visible_edge():
    x = np.ones((288,384),dtype=bool)
    assert np.isnan(score.feature(x,~x))


def test_rgb_results():
    for study in (old,score):
        d = study.report()
        stored = study._read(study.ROOT/'results.json')
        for result in (d,stored):
            result.pop('cpu')
        assert d==stored
