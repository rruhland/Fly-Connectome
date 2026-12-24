import json
import subprocess

import numpy as np
from scripts.continual import free_motion_fit as fit, free_motion_score as audit


def test_joint_readout_matches_python():
    initial=np.random.default_rng(779)
    data=fit.examples(initial,4)
    policy=json.loads((fit.ROOT/'inverse.json').read_text())
    pred=fit.predict(data,np.asarray(policy['projection']),np.asarray(policy['weights']))
    result=subprocess.run(['node','-e',"""
        const {inverse}=require('./scripts/continual/free_motion.cjs');
        const data=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
        console.log(JSON.stringify(data.map(r=>inverse(...r.slice(1,4),r.slice(4,7),
                         r.slice(7,10),r.slice(10,13),r.slice(13,16)))));
    """],input=json.dumps(data.tolist()),capture_output=True,text=True,check=True)
    np.testing.assert_allclose(pred,np.array(json.loads(result.stdout)),rtol=1e-9,atol=1e-10)


def test_closed_loop_and_identical_opening():
    g,h=audit.load(False)
    d=json.loads((fit.ROOT/'results.json').read_text())
    assert dict(audit.grade(g),groups=g,hashes=h)==d
    for a,b in zip(g['first'],g['all'],strict=True):
        assert a['contacts'][:2]==b['contacts'][:2]
        assert 0<a['learned']<a['reads'] and b['learned']==b['reads']
