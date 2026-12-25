import numpy as np

from scripts.continual import motion_axes as study


def test_learn_from_images_and_encoders():
    source = study.load(study.earlier.ROOT/'results.json',set())
    d = study.load(study.ROOT/'results.json',set())
    model = study.train((r['views'],r['q']) for r in source['rows'])
    assert model==d['model'] and model['n']==48
    assert all(d[k]==v for k,v in study.grade(d['rows']).items())
    for k in study.MODES:
        u,stops = study.commands(model['axes'],k)
        assert len(u)==110 and np.all(np.abs(np.diff(u,axis=0))<=2*study.STEP)
        for end in stops:
            assert np.all(u[end-5:end]==u[end-1])
