import json
import subprocess

import numpy as np

from scripts.continual import recovery_fit_score as grade


def test_practiced_readout_matches_numerical_fit_and_dynamics_limits():
    weights = np.array([json.loads(grade.learned.MODEL.read_text())['w']])
    rng = np.random.default_rng(1446)
    cases,expected = [],[]
    for p in (3.,6.75,12.):
        for h in np.linspace(-12,12,33):
            body = rng.uniform(-.2,1.1,3)
            u = rng.integers(-34,35,(1,3))
            v = rng.integers(-8,9,(1,3))
            cases.append([dict(h=h,p=p),.55,2.1,body.tolist(),u[0].tolist(),v[0].tolist()])
            expected.append(grade.learned.renewal(weights,h,p,body,u,v)[0])
    script = """
      const {practiced}=require('./scripts/continual/recovery_fit.cjs');
      const rows=JSON.parse(require('fs').readFileSync(0,'utf8'));
      process.stdout.write(JSON.stringify(rows.map(x=>practiced(...x))));
    """
    raw = subprocess.check_output(['node','-e',script],input=json.dumps(cases),text=True)
    observed = np.array(json.loads(raw))
    np.testing.assert_array_equal(observed,expected)
    assert abs(observed).max()<=8
    assert abs(observed-np.array([c[-1] for c in cases])).max()<=4


def test_recovery_gate_protects_runs_and_both_types_of_motion():
    active = dict(hits=41,reached=[21,13,7,0])
    paired = dict(tail=[.8,.9],**{k:dict(learner=dict(fast=1.),reset=dict(fast=2.))
                                 for k in ('measured','issued')})
    assert grade.gate(active,active,paired)
    assert not grade.gate(dict(active,reached=[22,13,6,0]),active,paired)
    assert not grade.gate(active,active,dict(paired,tail=[1.,.9]))
    for kind in ('issued','measured'):
        tied = dict(paired[kind],learner=dict(fast=2.))
        assert not grade.gate(active,active,dict(paired,**{kind:tied}))
