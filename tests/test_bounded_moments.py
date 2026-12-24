import json
from pathlib import Path
import subprocess

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LIMIT = 8 * 360 / 4096


def test_recover_bounded_moments_and_preserve_pending_motion():
    # Independent columns at h=3. At integer ages the rate is the average
    # of adjacent impulse weights, with zero extension at both ends.
    gains = np.radians([-.28278389007208027, -.3095656969720473, -.23798157669174813]) * 30
    columns = np.array([[1, 1, 1, .5, .6, .3, 0, 0, 0],
                        np.tile(gains, 3) * [.25, .20, .35, .5, .5, .5, .25, .3, .15]])
    multipliers = np.array([.65, 19.])
    means = LIMIT * np.tanh(columns.T @ multipliers / LIMIT)
    demand = columns @ means + [.35**2, .016**2] * multipliers
    out = subprocess.check_output(['node', '-e', """
      const {bounded}=require('./scripts/continual/bounded_response.cjs');
      const {direct}=require('./scripts/continual/joint_moments.cjs');
      const w=[[0,.5,.5],[0,.6,.4],[0,.3,.7]];
      const history=[[.1,.2,0],[.2,-.3,.1],[0,.1,-.2]];
      const args=[w,history,[.1,.2,.3],3];
      const pending=direct(...args,0,0).pending;
      const target=JSON.parse(process.argv[1]).map((x,j)=>x+pending[j]);
      console.log(JSON.stringify({pending,result:bounded(...args,...target)}));
    """, json.dumps(demand.tolist())], text=True, cwd=ROOT)
    row = json.loads(out)
    assert row['result']['pending'] == row['pending']
    np.testing.assert_allclose(row['result']['change'], means[:3], atol=1e-9, rtol=0)


def test_small_signal_extreme_demand_and_absent_authority():
    subprocess.run(['node', '-e', """
      const assert=require('node:assert/strict');
      const {bounded}=require('./scripts/continual/bounded_response.cjs');
      const {direct}=require('./scripts/continual/joint_moments.cjs');
      const w=Array(3).fill([0,.25,.5,.25,0,0,0,0]);
      const args=[w,w.map(a=>a.map(()=>0)),[0,0,0]];
      const small=[...args,3.25,-.0001,.00001];
      const linear=direct(...small).change;
      const b=bounded(...small);
      b.change.forEach((x,j)=>assert.ok(Math.abs(x-linear[j])<1e-10));
      const max=8*360/4096;
      const strong=bounded(...args,2.5,-4,.45).change;
      assert.ok(strong.every(x=>x<0 && x>=-max));
      assert.ok(strong.some(x=>x<-.99*max));
      assert.ok(bounded(...args,.25,-4,.45).change.every(x=>x===0));
      assert.throws(()=>bounded(...args,0,0,0),/arrival interval/);
    """], cwd=ROOT, check=True)
