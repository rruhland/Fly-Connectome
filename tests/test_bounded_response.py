import numpy as np
from scripts.continual import bounded_response as skill,bounded_response_score as audit


def test_nonexpanding_with_frozen_evidence():
    m = skill.Memory()
    rng = np.random.default_rng(379)
    for _ in range(150):
        q,v,ref,u,x,y = rng.normal(size=(6,5))*.075
        a = q+m.step(q,v,ref,u)
        b = x+m.step(x,v,ref,u)
        assert (abs(a-b)<=abs(q-x)+1.e-12).all()
        np.testing.assert_allclose(m.step(q,v,ref,u,y)+q,a)
        np.testing.assert_allclose(m.weights.sum(0),1.)
        assert m.weights.min()>0


def test_temporal_labels_and_independent_forks():
    rng = np.random.default_rng(379)
    q,ref = rng.normal(size=(2,19,5))*.01
    trained = skill.Memory()
    before = trained.weights.copy()
    d,m = audit.drop(q,ref,trained,audit.model.Memory(False))
    assert m.n==len(q)-2
    q[5:] += .3
    other,_ = audit.drop(q,ref,trained,audit.model.Memory(False))
    for i in range(4):
        assert d[i]['online']==other[i]['online'] and d[i]['label']!=other[i]['label']
    np.testing.assert_array_equal(before,trained.weights)


def test_matching_references():
    d = audit.trial.phase._read(audit.ROOT/'results.json.gz')
    assert all(audit.digest(k)==v for k,v in d['pins'].items())
    assert all(d[k]==v for k,v in audit.compare(d['groups'],d['stats']).items())
    assert len(d['table'])==12 and len(d['launches'])==15
