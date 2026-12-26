import json
import subprocess

import numpy as np
import pytest

from scripts.continual import feedback_motion as motion, moment_share_score as balance
from scripts.continual.arm_profile import PRIOR


@pytest.mark.parametrize('mode',['all','local','copy'])
def test_prediction_matches_batch(mode):
    model = motion.Feedback(json.loads(PRIOR.read_text())['broad'],mode)
    precision = np.linalg.inv(model.P)
    target = precision@model.w
    rng = np.random.default_rng(55)
    for _ in range(3):
        model.reset()
        a = b = None
        for t in range(14):
            u,q = rng.normal(size=(2,3))
            if a is not None:
                precision += a.T@a
                target += a.T@(q-b)
            p = model.tick(u,q)
            a,b = model.x,q
            np.testing.assert_allclose(p,a@np.linalg.solve(precision,target),atol=1e-10)


def test_zero_and_frozen():
    model = motion.Feedback(json.loads(PRIOR.read_text())['broad'])
    before = model.w.copy()
    assert not model.tick(np.zeros(3),np.zeros(3)).any()
    for _ in range(10):
        model.tick(np.ones(3),np.ones(3),False)
    np.testing.assert_array_equal(model.w,before)
    assert not model.x.any()


def test_balance_independent_pitch_speed_and_cost():
    rng = np.random.default_rng(84)
    examples = []
    for h in (.125,.8,2.4,6.,9.3,17.):
        for _ in range(4):
            examples.append([rng.normal(size=(3,8)).tolist(),rng.normal(size=(3,8)).tolist(),
                             h,rng.normal(size=3).tolist()])
    code = """const test=require('./scripts/continual/moment_share.cjs');
const inputs=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
console.log(JSON.stringify(inputs.map(x=>test.balance(...x))));"""
    results = json.loads(subprocess.check_output(['node','-e',code],input=json.dumps(examples),text=True))
    assert any(r['saved']>0 for r in results)
    for (w,u,h,x),r in zip(examples,results,strict=True):
        y = np.array(r['change'])
        m = balance.moments(np.array(w),h)
        assert max(abs(y-x))<=motion.STEP+1e-12
        np.testing.assert_allclose(m@y,m@x,atol=1e-11)
        assert r['saved']>=0
        assert abs(balance.cost(w,u,x)-balance.cost(w,u,y)-r['saved'])<1e-10
