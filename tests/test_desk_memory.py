from pathlib import Path
import shutil
import subprocess
import pytest


@pytest.mark.skipif(not shutil.which('node'),reason='Node required for donor')
def test_selective_recall_and_fresh_state():
    subprocess.run(['node','-e',"""
        const {restore,save}=require('./scripts/continual/desk_memory.cjs');
        const assert=require('node:assert/strict');
        for(const role of ["carry","body","effect","reset","fixed"]) {
          const a=restore(role,{});
          a.effect.mass=101;
          a.effect.sum=-12;
          a.effect.count=3;
          a.recover.memory[2].observed=19;
          const snapshot=JSON.parse(JSON.stringify(save(role,a.effect,a.recover)));
          const b=restore(role,snapshot);
          assert.equal(b.effect.count,0);
          assert.equal(b.effect.history.length,0);
          assert.equal(b.effect.mass===101,["carry","effect"].includes(role));
          assert.equal(b.recover.learner.memory[2].observed===19,["carry","body"].includes(role));
          assert.deepEqual(save(role,b.effect,b.recover),snapshot);
          assert.strictEqual(b.recover.learner.memory,b.recover.memory);
          assert.equal(b.recover.learner.ready,false);
        }
    """],cwd=Path(__file__).resolve().parents[1],check=True)
