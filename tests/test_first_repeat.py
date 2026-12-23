from pathlib import Path
import shutil
import subprocess
import pytest


@pytest.mark.skipif(not shutil.which("node"),reason="Need the table donor")
def test_unperturbed_early_policy_and_fixed_lag():
    subprocess.run(["node","-e","""
      const assert=require("node:assert/strict");
      const {create}=require("./scripts/continual/first_repeat.cjs");
      for(let i=0;i<4;i++) {
        const file='./artifacts/cl735_first_flight/part-'+i+'.json.gz';
        const data=JSON.parse(require('node:zlib').gunzipSync(require('node:fs').readFileSync(file)));
        for(const r of data.filter(r=>r.role==='lead'||r.role==='early')) {
          const step=create(r.role,0,r.swap),fixed=create("locked",0,r.swap);
          for(const t of r.trace) {
            const {steps,onset,...actual}=step(t.obs);
            const parsed=JSON.parse(JSON.stringify(actual));
            for(const k of Object.keys(parsed)) assert.deepEqual(parsed[k],t[k]);
            const control=fixed(t.obs);
            if(control.started) assert.deepEqual(control.lag,[2,2,2]);
          }
        }
      }
    """],cwd=Path(__file__).resolve().parents[1],check=True)
