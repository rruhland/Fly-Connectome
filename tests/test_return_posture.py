import json
import subprocess
import numpy as np
from scripts.continual import return_posture_score as trial


def test_bias_signed_memory_and_limit():
    code = """
    const {bias}=require('./scripts/continual/return_posture.cjs');
    console.log(JSON.stringify([[],[1],[1,-1],[10],[-10]].map(bias)));
    """
    out = json.loads(subprocess.check_output(['node','-e',code],text=True))
    np.testing.assert_allclose(out,[0,.5,0,24*trial.STEP,-24*trial.STEP])


def test_correct_only_after_available_labels():
    d = json.loads((trial.ROOT/'results.json').read_text())
    for group in d['counts']:
        errors = []
        for r,b in zip(group['correct'],group['neutral'],strict=True):
            assert b['goal']==0
            limit = 24*trial.STEP
            assert np.isclose(r['goal'],np.clip(sum(errors)/(1+len(errors)),-limit,limit))
            if r['error'] is not None:
                errors.append(r['error'])
            for s in (r,b):
                if s['travel'] is not None:
                    assert 0<=s['travel']<=204
    assert not any(d['passed'].values())
