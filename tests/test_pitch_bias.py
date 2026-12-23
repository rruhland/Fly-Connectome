from pathlib import Path
import shutil
import subprocess

import pytest

pytestmark=pytest.mark.skipif(not shutil.which('node'),reason='Node required for donor')


def test_preserve_original_before_first_past_crossing():
    subprocess.run(['node','-e',"""
        const {create}=require('./scripts/continual/pitch_bias.cjs');
        const assert=require('node:assert/strict');
        const data=JSON.parse(require('node:zlib').gunzipSync(require('node:fs').readFileSync(
            './artifacts/cl726_motion_credit/part-0.json.gz')));
        for(const row of data.filter(r=>r.role==='lead')) {
            const online=create('online',row.swap),base=create('lead',row.swap);
            for(const r of row.trace) {
                const a=online(r.obs),b=base(r.obs);
                if(a.effect.cue) {
                    assert.ok(a.effect.cue.index+1<=r.i+15);
                    assert.ok(Math.abs(a.effect.bias)<=3*Math.PI/180);
                    break;
                }
                assert.equal(a.effect.slope,b.effect.slope);
                assert.deepEqual(a.issued,b.issued);
                assert.deepEqual(a.steps,b.steps);
            }
        }
    """],cwd=Path(__file__).resolve().parents[1],check=True)
