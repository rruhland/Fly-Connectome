import json
import os
import subprocess

import numpy as np
import pytest

from scripts.continual import coupled_timing as motor, coupled_timing_score as check


def test_direct_js_interpolation_matches_independent_python():
    data = [[h, stage, s] for h in (-17., -4.6, .5, 5., 12.) for stage in range(3)
            for s in (-1., -.18, 0., .3, 1.)]
    program = """
    const {weight}=require('./scripts/continual/coupled_timing.cjs')
    const input=JSON.parse(require('fs').readFileSync(0,'utf8'))
    console.log(JSON.stringify(input.map(([h,k,s])=> weight(h,k>0,k===2,s))))
    """
    env = dict(os.environ, CL1709_PLANT=json.dumps(motor.curves(0)))
    result = subprocess.check_output(['node', '-e', program], input=json.dumps(data),
                                     text=True, env=env)
    fit = json.loads(motor.FIT.read_bytes())
    expected = [check.ratio_weight(h, j, s, fit) for h, j, s in data]
    np.testing.assert_allclose(json.loads(result), expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize('g', range(4))
def test_preparation_precedes_every_changed_decision(g):
    constants = motor.observe.acquire.learned()
    a, b = [check.read(motor.path(g, mode)) for mode in ('clock', 'both')]
    assert a[0]['trace'] == b[0]['trace']
    for history in [a, b]:
        assert not any(t['started'] for t in history[-1]['trace'])
        for r in history:
            s = check.response(r)
            assert abs(s) <= 1
            early = dict(prefix=r['prefix'], idle=r['idle'])
            assert motor.signal(early, constants) == pytest.approx(s)
            for t in r['trace']:
                if 'clockEvidence' in t:
                    assert t['clockEvidence'][0] == pytest.approx(s)
                    assert abs(t['clockEvidence'][1]) <= 1
                    assert t['obs']['allowed'] and not t['stopped']
