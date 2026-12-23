from pathlib import Path
import subprocess
import json
from scripts.continual import action_memory as study, action_memory_score as audit


def test_no_late_acceleration_and_zero_correlation_identity():
    subprocess.run(['node','-e',"""
      const assert=require('node:assert/strict');
      const {condition,memory}=require('./scripts/continual/action_memory.cjs');
      const {direct}=require('./scripts/continual/joint_moments.cjs');
      assert.equal(memory.pairs,23366);
      const w=Array(3).fill([0,.25,.5,.25,0,0,0,0]);
      const x=Array(3).fill([.45,0,0,0,0,0,0,0]);
      for(const h of [.25,.5,.75,1]) {
        const v=condition(memory.rho,w,x,[0,0,0],h,2,.4);
        assert.ok(v.change.every(y=>y>=0 && y<.225));
      }
      const zero=condition(0,w,x,[0,0,0],6,1,.1);
      const base=direct(w,x,[0,0,0],6,1,.1);
      assert.equal(zero.capped,.1);
      assert.ok(zero.change.every((y,i)=>Math.abs(y-base.change[i])<1.e-12));
    """],check=True,cwd=Path(__file__).resolve().parents[1])


def test_unchanged_late_diagnostic():
    new=json.loads((study.ROOT/'results.json').read_text())['late']['independent']
    old=json.loads((study.old.ROOT/'authority.json').read_text())['groups']['online']
    for col in ('forecast','actual'):
        r=old[('impact' if col=='actual' else col)+'_before_onset']
        assert new[col]==dict(n=r['reads'],maxed=r['eight_count'],reversals=r['reversed'])
    for row in study.play.read(study.ROOT/'part-2.json.gz'):
        assert audit.late(row)['forecast']['maxed']==0
