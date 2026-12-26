import json
import subprocess
import numpy as np
import pytest
from scripts.continual import stopping_room as law, stopping_play_score as score
from scripts.continual import stopping_reversals as turns


def test_brake_is_maximal_and_continuable():
    axis = np.arange(69)
    v = law.capacity(axis)
    assert np.all(v+np.maximum(0,v-4)<=axis)
    assert np.all(np.maximum(0,v-4)<=law.capacity(axis-v))
    assert np.all((v==8)|(v+1+np.maximum(0,v+1-4)>axis))


def test_js_absolute_and_relative_travel():
    data = np.array([[d,x,o] for o in (-18,0,18) for x in range(-34,35) if abs(x+o)<=34
                    for d in (-8,-3,0,3,8)])
    snippet = """const {bounded}=require('./scripts/continual/stopping_play.cjs');
    console.log(JSON.stringify(JSON.parse(require('node:fs').readFileSync(0)).map(x=>bounded(...x))));"""
    actual = json.loads(subprocess.check_output(['node','-e',snippet],input=json.dumps(data.tolist()).encode()))
    expected = law.safe(*data.T)
    np.testing.assert_array_equal(expected,actual)
    assert abs(expected+data[:,1]+data[:,2]).max()<=34


def test_first_read_is_prior_and_next_observation_is_causal():
    model = law.Session('instant')
    model.begin()
    assert model.read(np.zeros(3))==model.body
    model.accept(np.array([.5,0.,0.]))
    before = model.body.copy()
    after = model.read(np.array([.12,0.,0.]))
    assert model.body==before and after!=before


def test_on_policy_recovery_detects_tampering():
    rows = score.read(0,'uniform','instant')
    assert score.rebuild(rows[:2],'instant')>0
    tick = next(t for t in rows[1]['trace'] if t['choice'])
    tick['choice']['body'][1] += .01
    with pytest.raises(AssertionError):
        score.rebuild(rows[:2],'instant')


def test_recorded_counts_and_no_held_activation():
    doc = json.loads((score.ROOT/'results.json').read_text())
    for p in doc['panels'].values():
        for mode in score.MODES:
            metrics = score.grade_all(p['rows'],mode)
            assert metrics==p['stats'][mode] and metrics['held']==metrics['grants']==0
        assert p['criteria']==score.criteria(p['stats'])
        assert p['criteria']['preserved'] and p['criteria']['guard']
    replay = json.loads((law.ROOT/'results.json').read_text())
    assert replay['proof']['branches']==56 and replay['proof']['worst']<1e-7
    for role in law.ROLES:
        assert law.summarize(replay['rows'],role)==replay['summary']['all'][role]


def test_rapid_turn_threshold_and_interval():
    a = np.array([0.,1.,0.,0.,1.,1.,1.,1.,0.])[:,None]
    found = turns.events(a)
    assert len(found)==1 and found[0][:3]==[0,1,3]
    assert not turns.events(a*.07)
    assert not turns.events(a[:3])
