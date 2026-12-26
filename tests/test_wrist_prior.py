import json

import numpy as np
from scripts.continual import wrist_prior as study, wrist_prior_check as check


def test_teacher_fit_uses_only_public_observations():
    data = json.loads((study.ROOT/'results.json').read_text())
    rows = data['training']
    assert len({r['seed'] for r in rows})==len(rows)==88
    assert len({tuple(r['x']) for r in rows})==len(rows)
    assert all(set(r)=={'x','y','source','seed'} for r in rows)
    stripped = [dict(x=r['x'],y=r['y']) for r in rows]
    for size,stored in zip(study.SIZES,data['models'],strict=True):
        fitted = study.fit(stripped,size)
        for k in fitted:
            np.testing.assert_allclose(fitted[k],stored[k],atol=1.e-12)
        assert study.estimate(fitted,None)==0.


def test_starts_and_passive_setup_are_separate_from_training():
    data = json.loads((study.ROOT/'results.json').read_text())
    examples = data['samples']
    training = {r['seed'] for r in data['training']}
    for group,rows in examples.items():
        assert training.isdisjoint(r['seed'] for r in rows)
        assert len(rows)==4
        for r in rows:
            pred = study.estimate(data['models'][-1],r['x'])
            assert abs(pred-r['pred'][-1])<1.e-9
        assert study.metrics(rows)['correct']==data['stats'][group]['correct']
    assert [r['seed'] for r in examples['fixed']]==[r['seed'] for r in examples['passive']]
    assert len({r['seed'] for rows in examples.values() for r in rows})==12


def test_study_holdout():
    data = json.loads((study.ROOT/'results.json').read_text())
    folds = json.loads((study.ROOT/'folds.json').read_text())
    for k,v in check.check(data['training'],data['samples']['passive']).items():
        np.testing.assert_allclose(v,folds[k],atol=1.e-12)
