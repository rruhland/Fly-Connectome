import json
import subprocess
import numpy as np
import pytest
from scripts.continual import response_preload as fit, response_preload_bounds as bounds
from scripts.continual import response_preload_feedback_score as feedback
from scripts.continual import response_preload_play_score as live


def test_active_response_matches_practice():
    w = json.loads(fit.MODEL.read_text())['w']
    code = """const {bias}=require('./scripts/continual/response_preload_play.cjs');
    process.stdout.write(JSON.stringify(JSON.parse(process.argv[1]).map(x=>bias(...x))));"""
    inputs = [[h,b] for h in [-12,-2.1,0,4.3,8.8]
              for b in [[.1,.7,.33],[.7,.1,.33],[.25,.35,2]]]
    outputs = json.loads(subprocess.check_output(['node','-e',code,json.dumps(inputs)]))
    np.testing.assert_allclose(outputs,[np.clip(w@fit.features(*item),-5,5) for item in inputs],atol=1e-10)


def test_first_active_arm_evidence_and_changed_command():
    rows = live.read(0,'learned')
    assert rows[0]==live.read(0,'frozen')[0]==live.read(0,'constant')[0]
    assert live.rebuild(rows[:2],0,'learned')>0
    t = next(x for x in rows[1]['trace'] if x.get('preload'))
    t['issued'][2] += live.replay.STEP
    with pytest.raises(AssertionError):
        live.rebuild(rows[:2],0,'learned')


def test_held_permission_and_speed_after_limits():
    data = json.loads((live.ROOT/'results.json').read_text())
    saved = json.loads((live.ROOT/'bounds.json').read_text())
    for mode in live.MODES:
        for g in range(4):
            rows = live.read(g,mode)
            assert not live.audit.interval(rows[-1])
            for row in rows:
                assert bounds.count(row)==saved['results'][mode]['events'].get(str(row['seed']),[])
    stats,checks = live.summary(data['rows'])
    assert checks==data['checks'] and stats==data['stats']
    assert checks['grants'] and not checks['pairs']


def test_practice_rebuild_and_scores():
    rows = json.loads(feedback.PREFIX.read_text())['rows']
    results = json.loads((feedback.ROOT/'results.json').read_text())
    assert len(rows)==24
    for r,d in zip(rows,results['rows'],strict=True):
        assert r['seed']==d['seed']
        assert feedback.grade(np.array(d['contacts']))==[min(h,3) for h in d['hits'][:-1]]
    a,b = [live.read(0,m)[0] for m in ('base','learned')]
    np.testing.assert_array_equal(feedback.hybrid(rows[0],a,b,'base'),rows[0]['commands'][0])
    assert results['summary']['different'][1]==0


def test_early_fit_receipts():
    case = next(fit.cases([]))
    x = fit.issue(case,np.zeros((1,fit.WIDTH)),None)[0]
    np.testing.assert_array_equal(x,case[1]['commands'][0])
    info = json.loads(fit.MODEL.read_text())
    assert len(info['keys'])==32 and len(set(row[1] for row in info['keys']))==20
    assert info['summary']['advance']
