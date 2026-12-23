from pathlib import Path
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.skipif(not shutil.which('node'),reason='Node required for donor')


def node(script):
    subprocess.run(['node','-e',"""
      const assert=require('node:assert/strict');
      const {Residual,wave,create}=require('./scripts/continual/recorded_motion.cjs');
      const {step}=require('./scripts/continual/execution_memory.cjs');
    """+script],cwd=Path(__file__).resolve().parents[1],check=True)


def test_no_response_until_motion_and_receipt():
    node("""
      for(const sign of [-1,0,1]) {
        const r=new Residual(sign);
        for(let i=0;i<20;i++) r.observe(i,0);
        assert.equal(r.onset,null);
        r.observe(20,4*step);
        r.observe(21,4*step);
        assert.equal(r.onset,21.21);
        assert.ok(r.at(21.21).every(x=>!x));
        assert.ok(r.at(21.20).every(x=>!x));
        assert.equal(Math.sign(r.at(22)[1]),sign);
        assert.ok(r.at(34).every(x=>!x));
        r.observe(35,-5*step);
        r.observe(36,0);
        assert.equal(r.onset,21.21);
      }
      assert.ok(wave[0].x.every(x=>Math.abs(x)<1e-12));
      assert.ok(wave.at(-1).x.every(x=>Math.abs(x)<1e-12));
    """)


def test_nominal_motor_replays_identically():
    node("""
      const {create:reference}=require('./scripts/continual/motion_credit.cjs');
      const raw=require('node:zlib').gunzipSync(require('node:fs').readFileSync(
        './artifacts/cl726_motion_credit/part-0.json.gz'));
      const records=JSON.parse(raw);
      for(const role of ['base','lead']) {
        const a=create(role,0),b=reference(role,false);
        for(const r of records.find(row=>row.role===role).trace) {
          const {onset,...out}=a(r.obs);
          assert.deepEqual(out,b(r.obs));
        }
      }
    """)


def test_forecasts_use_only_available_records():
    node("""
      const {fresh,replay}=require('./scripts/continual/settling_transfer.cjs');
      const {parse,fit}=require('./scripts/continual/desk_response.cjs');
      const tape=parse(require('node:child_process').execFileSync('git',['show',
        'aa3cc1bef6b0:artifacts/real_bouncing/desk65/readings.csv'],{encoding:'utf8'}));
      const gain=fit(tape.slice(0,10));
      const sample=tape.find(t=>t[0].id===56);
      const run=t=>replay(t,gain,fresh(),{online:fresh(),rotated:fresh(),cold:fresh()});
      const a=run(sample),b=structuredClone(sample);
      b[8].q[1]+=1;
      assert.deepEqual(a.slice(0,7),run(b).slice(0,7));
      assert.deepEqual(a[7].forecast,run(b)[7].forecast);
      assert.notDeepEqual(a[8].forecast,run(b)[8].forecast);
      assert.deepEqual(run(sample.slice(0,13)),a.slice(0,12));
    """)


def test_joint_step_has_no_early_motion_and_settles():
    node("""
      const {basis}=require('./scripts/continual/joint_settling.cjs');
      const {params}=require('./artifacts/cl728_joint_settling/fit.json');
      assert.deepEqual(basis(-.001,params),[0,0]);
      assert.deepEqual(basis(0,params),[0,0]);
      const [a,b]=basis(10,params);
      assert.ok(Math.abs(a-1)<1e-12 && Math.abs(b)<1e-12);
    """)
