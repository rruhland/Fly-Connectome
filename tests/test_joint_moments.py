import json
from pathlib import Path
import subprocess

import numpy as np
from scripts.continual import joint_moments as study, joint_moments_score as score


def test_readout_equals_conditional_first_increment():
    # Independent response columns from a finite-dimensional regression
    # for an integer horizon. No issued history in this algebra check.
    result=subprocess.check_output(['node','-e',"""
        const {direct}=require('./scripts/continual/joint_moments.cjs');
        const {body}=require('./scripts/continual/action_identity.cjs');
        const {ready,degrees}=require('./scripts/continual/delayed_contacts.cjs');
        const response=[[0,.5,.5],[0,.6,.4],[0,.3,.7]];
        const r=direct(response,response.map(x=>x.map(()=>0)),[.1,.2,.3],3,-.5,.11);
        console.log(JSON.stringify([r,body(ready).tangent[2].slice(1,4).map(x=>x*30/degrees)]));
    """],text=True)
    r,g=json.loads(result)
    X=np.array([[1,1,1,.5,.6,.3,0,0,0],np.array(g*3)*[.25,.20,.35,.5,.5,.5,.25,.3,.15]])
    expected=X.T @ np.linalg.solve(X@X.T+np.diag([.35**2,.016**2]),[-1.1,.11])
    np.testing.assert_allclose(r['change'],expected[:3],atol=1.e-10)


def test_recompute_encoder_only_and_shadow_policy():
    subprocess.run(['node','-e',"""
      const assert=require('node:assert/strict');
      const {actor}=require('./scripts/continual/joint_moments.cjs');
      const {ready,degrees}=require('./scripts/continual/delayed_contacts.cjs');
      const {encoder,add}=require('./scripts/continual/action_identity.cjs');
      const raw=require('node:fs').readFileSync('artifacts/cl739_joint_moments/part-2.json.gz');
      for(const r of JSON.parse(require('node:zlib').gunzipSync(raw)).filter(x=>x.role!=="early")) {
        const run=actor(r.role);
        for(const t of r.trace) {
          const out=JSON.parse(JSON.stringify(run(t.obs,encoder(add(ready,t.measured,1/degrees)))));
          assert.deepEqual(out.issued,t.issued);
          assert.deepEqual(out.readout,t.readout);
        }
      }
    """],check=True,cwd=Path(__file__).resolve().parents[1])


def test_trimmed_learning_and_displacement():
    groups=json.loads((study.ROOT/'results.json').read_text())['groups']
    e=score.contrast(groups['online'],groups['early'])
    assert e['lost_second']==4 and e['triple_trim']==0
    assert not score.qualifies(e,3,True)
    assert score.qualifies(score.contrast(groups['online'],groups['frozen']),2)
