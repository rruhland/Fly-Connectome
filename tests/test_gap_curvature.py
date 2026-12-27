import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import gap_curvature as model
from scripts.continual import gap_curvature_score as score
from scripts.continual import gap_curvature_coverage as check


def test_affine_flight_and_age_identification():
    t = np.arange(100.,310.,32.)
    reads = np.arange(0.,350.,10.)
    lift = 7*np.cos(reads/25.)
    ball = 125.+.03*t-4905*((t-t.mean())*.001)**2
    for age in (10,37,70):
        gap = (ball-np.interp(t-age,reads,lift))/20.
        loss,_ = model.fit(t,gap,(reads,lift))
        assert model.best(loss['nominal'])==age
        assert min(loss['nominal'])<1.e-20
        modified,_ = model.fit(t,gap+2.5+.004*t,(reads,lift))
        np.testing.assert_allclose(modified['nominal'],loss['nominal'],atol=1.e-9)
    with pytest.raises(ValueError):
        model.geometry(t-40.,(reads,lift))


def test_clock_is_unobservable_during_constant_velocity():
    t = np.array([100.,120.,157.,190.,244.])
    reads = np.arange(0.,300.,10.)
    _,paddle = model.geometry(t,(reads,5+reads*.3))
    assert model.witness(paddle)['tolerance']<1.e-9
    assert model.witness(paddle)['unique']==[False,False]
    assert model.best(np.zeros_like(model.AGES))==40


def test_witness_and_order():
    reader = model.Reader()
    rows = list(score.desk({}))
    assert reader.predict()['nominal']==40
    for key,points,trace,_ in rows:
        before = reader.predict()
        seen = reader.finish(points,trace)
        if key==52:
            assert seen['reason']=='missing_pair'
            assert reader.predict()==before
            continue
        gaps = [p.gap for p in points if p.kept and p.stamp in seen['times']]
        tol,_ = check.verify(seen['times'],gaps,trace)
        assert tol==pytest.approx(seen['witness']['tolerance'])
        assert tol<.77
    assert reader.n==7 and reader.predict()['nominal']==61


def test_strict_and_one_failure_are_different():
    parts = [[10,11,12],[12,14],[]]
    assert check.surviving(parts)==[]
    assert check.surviving(parts,1)==[12]
    assert check.ranges([10,11,12,16,19,20])==[[10,12],[16,16],[19,20]]
    assert check.union([]) is None
    assert check.union([[1,2],None]) is None


def test_saved_scores_and_dependency_hashes():
    base = json.loads(gzip.decompress(score.RESULT.read_bytes()))
    extra = json.loads(check.RESULT.read_bytes())
    for d in (base,extra):
        for path,digest in d['pins'].items():
            assert sha256(Path(path).read_bytes()).hexdigest()==digest
    for k,groups in base['groups'].items():
        s = score.summarize(groups)
        assert base['stats'][k]==s and s['unique']==s['usable']*2
        if k!='desk':
            assert s['later']['mae']['fixed']<s['later']['mae']['nominal']
        for g in groups:
            assert g['rows'][0]['prior']['nominal']==40
    assert extra['all']==[] and extra['one']==[[10,15],[39,58]]
    for mode in ('base','one','strict'):
        assert [r['seed'] for r in extra['rows'] if r[mode]['predicted'] is not None]==[54]
