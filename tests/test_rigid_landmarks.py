import json
import numpy as np
from scripts.continual import rigid_landmarks as study


def test_offset_for_grip_pivot():
    np.testing.assert_array_equal(study.pivot(0.),np.zeros(3))
    for angle in (2.5, -4.):
        a=np.deg2rad(angle)
        np.testing.assert_allclose(study.pivot(angle),.092*np.array([0.,np.cos(a)-1.,-np.sin(a)]),atol=1.e-12)
        assert abs(np.linalg.norm(study.pivot(angle)+[0.,.092,0.])-.092)<1.e-12


def test_original_predictions_and_controls():
    d=json.loads((study.ROOT/'results.json').read_text())
    ref=json.loads((study.base.ROOT/'results.json').read_text())
    assert d['models'][2]==ref['model']
    for r,s in zip(d['rows']['nominal'],ref['rows']['nominal'],strict=True):
        assert r['seed']==s['seed'] and r['original']==s['estimate']
    for k,rows in d['rows'].items():
        assert study.grade(rows)==d['scores'][k]
        assert not any(831001<=v['seed']<=831256 for v in rows)
    assert d['scores']['pivot']['passed']
    assert not d['scores']['new']['passed']
    assert d['scores']['blocked']['used']==0
