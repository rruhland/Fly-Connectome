import json
import subprocess
from scripts.continual import late_authority_score as audit


def test_matched_decisions():
    g,h=audit.load(False)
    d=json.loads((audit.study.ROOT/'results.json').read_text())
    assert dict(audit.grade(g),groups=g,hashes=h)==d
    assert d['scores']['gradual']['triple']==7
    assert not any(x['passed'] for x in d['checks'].values())


def test_interpolation_and_one_read_cutoff():
    subprocess.run(['node','-e',"""
      const {decision}=require('./scripts/continual/late_authority.cjs');
      const {step}=require('./scripts/continual/execution_memory.cjs');
      const assert=require('node:assert/strict');
      const w=[[0,1],[1/16,15/16],[.25,.75]];
      const old=Array(3).fill(16*step),change=Array(3).fill(4*step);
      const act=(role,h)=>decision(role,w,old,h,change);
      assert.deepEqual(act('local',1).gain,[0,.5,1]);
      assert.deepEqual(act('local',1).change,[-4*step,0,4*step]);
      assert.deepEqual(act('coast',1).change,[0,2*step,4*step]);
      assert.deepEqual(act('cut',1).change,Array(3).fill(-4*step));
      assert.deepEqual(act('cut',1.001).change,change);
      assert.deepEqual(act('local',2).change,change);
    """],check=True)
