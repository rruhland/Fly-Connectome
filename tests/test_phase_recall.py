from pathlib import Path
import shutil
import subprocess
import pytest

pytestmark=pytest.mark.skipif(not shutil.which('node'),reason='Node required for donor')


def run(code):
    subprocess.run(['node','-e',"const assert=require('node:assert/strict');"+code],
                   cwd=Path(__file__).resolve().parents[1],check=True)


def test_available_angle_motion_and_clock_sign():
    run("""
      const {estimate}=require('./scripts/continual/impact_clock.cjs');
      const history=[0,.02,.04,.06,.08];
      assert.equal(estimate(history,4/30,.03),null);
      assert.equal(estimate(history,2/30,null),null);
      const e=estimate(history,2/30,.03);
      assert.ok(e.shift>0 && e.shift<.02);
      assert.ok(estimate([0,0,0,0],2/30,.03).shift===0);
      assert.equal(estimate(history,2/30,1).shift,-.04);
      assert.deepEqual(e,estimate(history.concat([-1,2]),2/30,.03));
    """)


def test_reset_and_misassigned_controls():
    run("""
      const {empty,correction,create}=require('./scripts/continual/phase_recall.cjs');
      const memory=empty();
      assert.equal(correction(memory,'phase',2),0);
      memory[0]={sum:.025,n:1};
      assert.equal(correction(memory,'lead',0),0);
      assert.equal(correction(memory,'phase',0),.02);
      assert.equal(correction(memory,'cross',2),.02);
      assert.equal(correction(memory,'phase',2),0);
      assert.equal(correction(memory,'fixed',1),.010);
      const e=create({role:'phase',swap:false,memory});
      e.step({allowed:false,samples:[]});
      assert.deepEqual(e.save(null),{memory,label:null});
    """)


def test_one_provisional_cue_requires_bracketing_feedback():
    run("""
      const {opening}=require('./scripts/continual/first_flight.cjs');
      const e={count:0,last:{time:.1,incoming:-1.7},history:[0,0,0,0],slope:()=>-.05};
      opening(e,.11);
      assert.ok(!e.open);
      e.history.push(0);
      opening(e,4/30);
      const original=e.open;
      assert.ok(original && original.time>original.at);
      e.last.time=.2;
      opening(e,.3);
      assert.strictEqual(e.open,original);
      assert.equal(e.count,0);
    """)
