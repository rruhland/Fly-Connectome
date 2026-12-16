import numpy as np
from scripts.continual import public_lesson as lesson


def test_no_teacher_information_from_test_shots():
    d = lesson._read(lesson.ROOT/'results.json.gz')
    assert d['scores']==lesson.score(d['rows'])
    assert all(lesson.digest(k)==v for k,v in d['pins'].items())
    hits = [r for r in d['rows'] if r['hit']]
    assert not {r['id'] for r in hits if r['panel']==0}&{r['id'] for r in hits if r['panel']==1}
    for panel in (0,1):
        train,test = [[r for r in hits if r['panel']==k] for k in (1-panel,panel)]
        for role in ('imitation','legal','public'):
            pred = lesson.predict(train,test,role)
            stripped = [dict(r,teacher=None,velocity=None,deficit=None) for r in test]
            np.testing.assert_array_equal(pred,lesson.predict(train,stripped,role))
            if role=='imitation':
                X = np.array([r['feature'] for r in train])
                Y = np.array([r['teacher'][:10] for r in train])
                for z,row in zip(pred,test,strict=True):
                    np.testing.assert_allclose(z,lesson.source.estimate(np.array(row['feature']),X,Y),atol=1.e-10)
