import json
import numpy as np
from scripts.continual import wrist_invariance as study
from scripts.continual.flight_lessons_score import load


def test_dual_feature_update_after_forecast():
    models = dict(position=[1.,-10.,.2])
    rows = [dict(inputs=dict(plus=v),label=y) for v,y in [([.2,10],2.),([.3,5],None),(None,0.)]]
    p = study.apply(rows,models,'plus')
    assert [r['position'] for r in p]==[1.,-1.,0.]
    assert [r['position_online'] for r in p]==[1.,0.,2.]


def test_rebuild_augmentation_and_grade():
    d = load(study.ROOT/'results.json',set())
    prior = json.loads(study.SOURCE.read_text())
    assert len(d['train'])==5*len(prior['train'])
    models = study.fit(d['train'],prior['model'])
    for k,w in d['models'].items():
        np.testing.assert_allclose(models[k],w,atol=1e-8)
    assert all(d[k]==v for k,v in study.grade(d['test'],d['models']).items())
