import json
import subprocess
from pathlib import Path

import numpy as np

from scripts.continual import first_write_frontier as linear


def test_rolling_speed_matches_convolution():
    js = """
const {extend,signal}=require('./scripts/continual/lift_duration.cjs');
const assert=require('node:assert/strict');
const e={last:{time:1,incoming:-1.15},open:{rise:1.2,ratio:.8},tick:59,count:0};
assert.equal(signal(e,'long',.54),undefined);
e.tick=60;
assert.equal(signal(e,'long',.54).law,.54);
assert.equal(signal(e,'confirmed',.54),undefined);
e.count=1;e.ratio=.57;
assert.equal(signal(e,'confirmed',.8).law,.57);
e.cue={};assert.equal(signal(e,'long',.54),undefined);
e.count=2;e.cue=null;assert.equal(signal(e,'long',.54),undefined);
e.count=1;e.ratio=.85;e.last.incoming=-2;
assert.equal(signal(e,'long',.54),undefined);
const bank=require('./artifacts/cl758_table_tool/prior.json');
console.log(JSON.stringify(bank.map(extend)));
"""
    bank = json.loads(linear.FILTERS.read_text())
    measured = json.loads(subprocess.check_output(['node','-e',js],text=True))
    expected = [np.convolve(x,[1/3]*3) for x in linear.kernels(bank)]
    np.testing.assert_allclose(linear.kernels(measured),expected,atol=1e-12)


def test_joint_frontier_is_bounded_by_each_contact():
    tests = [(np.r_[0.,np.full(4,offset)],np.vstack((np.zeros(3),np.full((4,3),sign))))
             for offset,sign in [(-4.,1.),(0.,-1.)]]
    args = (np.zeros(3),)*4+(None,)
    joint = linear.frontier(tests,*args)
    assert joint['free']==-2
    assert joint['hold']==-4
    assert all(linear.frontier([x],*args)['free']>joint['free'] for x in tests)


def test_margins_count_only_observed_third_contacts():
    data = json.loads(Path('artifacts/cl1222_joint_margin/results.json').read_text())
    for s in data['scores'].values():
        for r in s['rows']:
            first,last = r['requirements']
            assert first['active']
            if not last['active']:
                assert last['actual']<last['minimum'] or last['rise']<45
            for stage in r['stages'].values():
                assert stage['joint']['free']<=stage['mean']['free']+1.e-6
                assert stage['smooth']['free']<=stage['joint']['free']+1.e-6
