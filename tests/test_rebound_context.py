import gzip
import json
import numpy as np
import pytest

from scripts.continual import speed_loss, rebound_lesson as memory, rebound_context as fit
from scripts.continual import rebound_play as run, ready_report_score as observed, constant_check


def test_velocity_law_depends_only_on_relative_speed():
    for delta in (-.08,.14):
        x = [speed_loss.response(v,delta) for v in np.linspace(1.25,2.,601)]
        assert x[0]==delta and x[-1]==0.
        assert speed_loss.response(1.675,delta)==pytest.approx(.5*delta)
        assert np.all(np.diff(x)*delta<=1.e-15)
        assert abs(speed_loss.response(1.85-1e-6,delta))<5.e-12
        assert abs(speed_loss.response(1.50+1e-6,delta)-delta)<5.e-12
    with pytest.raises(ValueError):
        speed_loss.source(.5)


def test_first_drop_and_reversed_feedback_use_same_context_function():
    info = run.policy()
    assert json.loads(run.MODEL.read_text())==info
    for k in ('carry','flipped','neutral'):
        assert run.readout(info,k,fit.DEFAULT)==info['motor']['one']
    assert run.readout(info,'shared',.51)==run.readout(info,'shared',.73)
    for d in (-.11,.01,.075,.11):
        np.testing.assert_allclose(run.readout(info,'carry',fit.DEFAULT+d),
                                   run.readout(info,'flipped',fit.DEFAULT-d),atol=1e-11,rtol=0)
    before = fit.initial()
    original = json.loads(fit.practice.MODEL.read_text())['models']
    for cue,k in ((.51,'weak'),(.73,'lively')):
        np.testing.assert_allclose(fit.readout(before,cue),original[k]['w'],atol=1e-11,rtol=0)


def test_visible_second_motion_independent_of_grades():
    with gzip.open(run.ROOT/'carry/part-0.json.gz') as f:
        records = json.load(f)
    r = records[0]
    result = memory.observe(r['detections'],[(t['obs']['now'],t['encoder']) for t in r['trace']])
    assert result==r['material_lesson']
    old = memory.arc.native(observed.simulated(r))['absolute']
    assert result['arc']['rise_mm']==pytest.approx(old['rise_mm'],abs=1.e-4)
    assert result['arc']['approach']==pytest.approx(old['approach'],abs=1.e-5)
    assert memory.observe([],[]) is None
    assert memory.observe(r['detections'],[]) is None
    assert memory.update(.52,None)==.52
    assert memory.update(.51,dict(value=1.))==.73
    assert memory.update(.73,dict(value=.3))==.51
    assert records[1]['material_prior']==memory.update(fit.DEFAULT,result)


def test_balanced_counterfactuals_and_control_restore():
    for j in range(8):
        assert sum(run.adjustment(g,j)>0 for g in range(4))==2
    for g in range(4):
        assert run.level(g,0)==run.level(g,7)
        assert [i for i in range(1,8) if run.adjustment(g,i)!=run.adjustment(g,i-1)]==[2,5]
    before = run.ROOT,run.FIRST,run.Material
    with constant_check.original():
        assert run.FIRST==133001 and run.Material is run.base.Ball
        assert run.adjustment(3,5)==0.
        assert [v[0][1] for v in run.offers(0)]==[run.level(0,j) for j in range(9)]
    assert before==(run.ROOT,run.FIRST,run.Material)


def test_held_controls_and_separate_training():
    info = run.policy()
    for g in range(4):
        with gzip.open(run.ROOT/'carry'/f'part-{g}.json.gz') as f:
            rows = json.load(f)
        assert len(rows)==9
        assert set(info['training']).isdisjoint(r['seed'] for r in rows)
        assert rows[0]['material_prior']==fit.DEFAULT
        assert all(not t['started'] for t in rows[-1]['trace'])
        assert rows[-1]['material_lesson'] is None
