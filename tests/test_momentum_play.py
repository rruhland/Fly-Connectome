import json
import subprocess
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.continual import body_choice, effect_bank, effect_probe_score, momentum, drift_authority, landing_bias


def test_forecast_does_not_learn_its_own_imagined_readings():
    with ZipFile(effect_probe_score.Z) as z:
        profile = json.loads(z.read('body-choice/desk-early.json'))
    model = body_choice.Choice([profile])
    model.tick([.1,.2,.3],[0.,0.,0.])
    before = model.models[0].save()
    last = model.pending.copy()
    u,q = np.zeros((4,3)),np.ones(3)*.08
    first = effect_probe_score.predict(model,q,u)
    effect_probe_score.predict(model,q,u+.1)
    np.testing.assert_array_equal(effect_probe_score.predict(model,q,u),first)
    assert model.models[0].save()==before
    np.testing.assert_array_equal(model.pending,last)


def test_bank_uses_previous_receipt_and_caps_memory():
    prior = json.loads(effect_probe_score.PRIOR.read_text())['broad']
    bank = effect_bank.Bank(prior,limit=2)
    u = np.array([.25,-.25,.1])
    for _ in range(3):
        bank.start()
        bank.read(np.zeros(3))
        expected = bank.base[:,:4].sum(axis=1)*u
        np.testing.assert_allclose(bank.travel(bank.base,[u]*4),expected)
        assert not bank.taps.any()
        bank.issue(u)
        np.testing.assert_array_equal(bank.local.w,bank.base.ravel())
        bank.read(u)
        assert not np.array_equal(bank.local.w,bank.base.ravel())
        bank.end()
    assert len(bank.saved)==2
    with pytest.raises(ValueError):
        bank.read([0,np.inf,0])


def test_momentum_runtime_matches_training_and_limits():
    data = json.loads(momentum.DATA.read_text())['rows']
    fitted = json.loads(momentum.WEIGHTS.read_text())['folds']
    samples,expected = [],[]
    for row in data:
        if 'params' not in row:
            continue
        p = fitted[row['group']//2]
        assert row['seed'] not in p['training']
        w = np.array(p['weights'])[None]
        u = momentum.commands(row,w)[0,:,1:4]
        origin = np.array(row['params'][111:114])
        velocity = np.diff(u,axis=0,prepend=origin[None])
        assert abs(velocity).max()<=8
        assert abs(np.diff(velocity,axis=0,prepend=np.zeros((1,3)))).max()<=8
        assert abs(u).max()<=34 and abs(u-origin).max()<=34
        assert np.all(u[row['length']:]==u[row['length']-1])
        for i in range(row['length']):
            h = row['h']-i
            if h<momentum.END:
                break
            a = (u[i-1]-origin if i else np.zeros(3))[None]
            v = (velocity[i-1] if i else np.zeros(3))[None]
            response = np.array(row['response'])
            samples.append([p['weights'],h,row['ratio'],response.tolist(),a[0].tolist(),v[0].tolist()])
            expected.append(momentum.changes(w,h,row['ratio'],response,a,v)[0])
    js = """
    const {delta} = require('./scripts/continual/momentum_play.cjs');
    const rows=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
    console.log(JSON.stringify(rows.map(x=>delta(...x))));
    """
    raw = subprocess.check_output(['node','-e',js],input=json.dumps(samples),text=True)
    np.testing.assert_array_equal(json.loads(raw),expected)


def test_small_tilt_round_trip_preserves_dynamics():
    params = np.array(json.loads(momentum.DATA.read_text())['rows'][0]['params'])
    other = drift_authority.tilt(params,2.)
    assert other[122]>params[122]
    np.testing.assert_allclose(np.linalg.norm(other[121:124]),1.)
    np.testing.assert_allclose(drift_authority.tilt(other,-2.),params,atol=1.e-12)


def test_bias_ignores_missing_and_separates_body_pitch():
    pair = dict(drift_r=1.8,interval_ms=240.)
    value = landing_bias.lesson(pair,-1.,2.)
    assert value==pytest.approx(np.degrees(.05)-1.)
    assert landing_bias.lesson(None,-1.,2.) is None
    assert landing_bias.lesson(pair,None,2.) is None
    assert landing_bias.bias([None,value,None])==pytest.approx(value/2)
    assert landing_bias.bias([12.,12.])==3.
    assert landing_bias.bias([])==0.


def test_incomplete_lessons_are_causal_and_powered_scores_match_records():
    from scripts.continual.incomplete_flight import ROOT
    data = json.loads((ROOT/'results.json').read_text())
    lessons = [r for group in data['histories'] for r in group['uses']]
    assert len(lessons)==9
    assert all(r['contacts']==1 and r['source']<r['seed'] for r in lessons)
    assert {r['source'] for r in lessons}=={129610,129631,132110,132131}
    for name,group in data['groups'].items():
        assert len(group)==32
        reported = data['summary'][name]['all']
        assert reported['second']==sum(r['active'][1:2]==[True] for r in group)
        assert reported['pair']==sum(r['active'][1:3]==[True,True] for r in group)
        assert all(not r['allowed'] and not r['wrote'] for r in data['waits'][name])
