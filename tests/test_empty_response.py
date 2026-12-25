from pathlib import Path

import numpy as np
from scripts.continual import empty_response as study,novel_blades as crossed


def test_calibration_is_invariant_to_image_shift_rotation_and_scale():
    d = study.load(crossed.ROOT/'results.json',set())
    item = d['groups'][1]
    for k,v in item['info'].items():
        t,x,y = np.array(v['frames']).T
        frames = np.column_stack((t,2*y-90,-2*x+300))
        p = study.identify(item['q'],frames,v['delay'])
        assert p['w']==v['model']['w'] and p['d']==v['model']['d']
        np.testing.assert_allclose(p['gain'],v['model']['gain'],atol=1.e-8)


def test_forecast_comparisons_keep_rigid_prediction_distinct():
    d = study.load(crossed.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in crossed.grade(d['groups']).items())
    for group in d['groups']:
        rigid = group['info']['rigid']['pending']
        assert any(v['rigid']!=v['local'] for v in rigid)
        for setup in group['info'].values():
            assert [v['rigid'] for v in setup['pending']]==[v['rigid'] for v in rigid]
    assert d['all']['first']['n']==16 and d['all']['later']['n']==48


def test_local_credit_does_not_reduce_model_speed_at_issued_write():
    r = study.load(Path('artifacts/cl1048_positive_credit/results.json'),set())
    for k in ['local','swapped']:
        records = [a for v in r['modes'] for a in v['writes'][k]]
        assert any(v['changed'] for v in records)
        assert all(v['gain']>=0. for v in records)
