import json
from pathlib import Path
import subprocess
from scripts.continual import common_lift_score as score


def test_duplicate_transfer_functions_recover_one_filter():
    subprocess.run(['node','-e',"""
      const {coupled}=require('./scripts/continual/common_lift.cjs');
      const {conditional}=require('./scripts/continual/face_policy.cjs');
      const {Surface}=require('./scripts/continual/face_response.cjs');
      const {prior}=require('./scripts/continual/tool_prior.cjs');
      const assert=require('node:assert/strict');
      const surface=new Surface('encoder');
      surface.coef=prior;
      for(let j=0;j<10;j++) surface.add(j/30,[Math.sin(j),j/10,.1],[]);
      const w=Array(3).fill([0,.25,.5,.25,0,0,0,0]);
      for(const h of [.2,1.5,3,6.9]) {
        const args=[w,w,[.2,.5,.1],h,-1,.29];
        const ref=conditional(surface,...args);
        const duplicate=coupled(surface,Array(4).fill(prior),...args);
        duplicate.change.forEach((x,i)=>assert.ok(Math.abs(x-ref.change[i])<1.e-8));
      }
    """],check=True)


def test_fixed_kinematic_reference_and_scores():
    d=json.loads((score.study.ROOT/'results.json').read_text())
    for p in d['hashes']:
        for r in score.audit.motor.play.read(Path(p)):
            for t in r['trace']:
                v=t.get('readout')
                if v is not None:
                    assert abs(v['demand'])<=abs(v['speed'])
                    assert r['role']=='full' or abs(v['demand'])<.306
            assert score.requests(r) in d['requests']
    for k in score.study.ROLES:
        assert d['checks'][k]['behavior']==all(score.gate(d['effects'][k][m]) for m in ['mean','drift'])
