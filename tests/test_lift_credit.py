from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.continual import hold_state, arrival_covariation as slope, moving_deadline as clock
from scripts.continual import lift_credit_score as stage, deadline_action_score as action


def data(study):
    result = json.loads((study.ROOT/'results.json').read_bytes())
    assert all(sha256(Path(k).read_bytes()).hexdigest()==v for k,v in result['hashes'].items())
    return result


def test_state_corrections_use_only_completed_intervals():
    rng = np.random.default_rng(889)
    a = rng.normal(size=(28,3))
    def fitted(x):
        return list(hold_state.corrections(x,hold_state.Fit(),hold_state.Fit(),hold_state.Fit()))
    r = fitted(a)
    a[10:] *= -1
    changed = fitted(a)
    for i in range(10):
        for role,v in r[i][1].items():
            np.testing.assert_array_equal(v,changed[i][1][role])
    assert not np.array_equal(r[10][1]['both'],changed[10][1]['both'])
    np.testing.assert_array_equal(r[9][1]['both'][9:],0.)


def test_public_hold_replay_and_error_decomposition():
    d = data(hold_state)
    raw = subprocess.check_output(['git','show',hold_state.old.DATA])
    rows = hold_state.replay(raw)
    assert rows==d['rows'] and len(rows)==72
    for r in rows:
        a = np.subtract(r['truth'],r['estimate']['quiet'])
        np.testing.assert_array_equal(a, np.subtract(r['end_error'],r['start_error']))
    assert hold_state.score(rows)['later']==d['later'] and not d['passed']


def test_correction_does_not_get_its_own_label_or_gravity_truth():
    d = data(slope)
    assert slope.score(d['rows'])['panels']==d['panels'] and not d['passed']
    for g in range(4):
        rows = [r for r in d['rows'] if r['g']==g]
        for r in rows:
            available = [s for s in rows if s['seed']<r['seed'] or
                         s['seed']==r['seed'] and s['confirmation']<=r['at']]
            assert r['prior']==len(available) and r['confirmation']>r['at']
            assert r['learned']==pytest.approx(sum(s['dt']*s['dv'] for s in available)/
                                               (1/900+sum(s['dt']**2 for s in available)))
            assert r['actual']['lead']>0
    for i in range(5):
        assert slope.steps((i+.21)/30)==slope.steps((i+.25)/30)==20*i+5
        assert slope.steps((i+.96)/30)==slope.steps((i+1)/30)==20*i+20


def test_pending_displacement_matches_fractional_lag_in_actor():
    args = np.random.default_rng(892)
    fixtures = []
    for h in (.2,1.,3.77,7.,11.2):
        w = args.uniform(-.2,.4,(3,8))
        history = args.uniform(-.5,.5,(3,8))
        q = args.uniform(-.8,.8,3)
        fixtures.append([w.tolist(),history.tolist(),q.tolist(),h,-1.2])
    js = """const m=require('./scripts/continual/deadline_action.cjs');
    const tests=JSON.parse(require('fs').readFileSync(0,'utf8'));
    console.log(JSON.stringify(tests.map(t=>m.shift(...t))));"""
    observed = json.loads(subprocess.check_output(['node','-e',js],input=json.dumps(fixtures).encode()))
    for v,(w,hist,q,h,incoming) in zip(observed,fixtures,strict=True):
        dz = clock.displacement(np.array(hist),np.array(w),h)
        assert v==pytest.approx(30*(np.dot(q,clock.LEVER)+dz)/incoming,abs=1.e-10)
    d = data(clock)
    assert d['passed'] and clock.score(d['rows'])['all']==d['all']


@pytest.mark.parametrize('module',[stage,action])
def test_paired_closed_loop_scoring(module):
    d = data(module)
    report = module.grade(d['groups'],d['waits'],d['holds'])
    assert report['checks']==d['checks'] and not report['passed']
    assert all(len(g)==8 for g in d['groups'].values())
    assert all(len(v)==4 and all(not t['wrote'] and not t['allowed'] for t in v) for v in d['waits'].values())
    assert report['effects']['plain']['active']['net']==0
    assert report['effects']['plain']['active']['gains']==report['effects']['plain']['active']['losses']==[]
