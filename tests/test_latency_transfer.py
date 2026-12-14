import numpy as np
from scripts.continual import latency_score as t


def test_paired_timing_transfer_reproduction():
    r = t.report()
    assert r == t.read(t.ROOT/'results.json')
    assert r['passed'] == dict(recognize=True,useful=False,holds=False,both=False)
    assert [r[k]['n'] for k in ('earlier','later')] == [142,61]
    for k in ('earlier','later'):
        scores = r[k]['scores']
        assert scores['full']['accuracy'] > .88
        assert scores['full']['displaced'][0]==0
        for role,v in scores.items():
            assert v['total']==sum(v['wins'])
            assert v['total']-scores['stock']['total']==sum(v['saved'])-sum(v['displaced'])
            assert v['correct']+sum(v['errors'])==2*r[k]['n']


def test_training_models_have_no_access_to_held_trials():
    with np.load(t.s.c.DATA) as d:
        archive = dict(d)
    expected=t.models(archive)
    for v in archive.values():
        v[133:]=0
    for k,w in t.models(archive).items():
        np.testing.assert_array_equal(w, expected[k])
