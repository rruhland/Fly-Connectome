import json
import subprocess

import numpy as np
from scripts.continual import lift_interval_score as scores,bounded_start


def test_interval_velocity_and_fractional_baseline():
    result=json.loads(subprocess.check_output(['node','-e',"""
      const {support,rates}=require('./scripts/continual/lift_interval.cjs');
      const {direct}=require('./scripts/continual/joint_moments.cjs');
      const assert=require('node:assert/strict');
      const w=[[0,.5,.5],[0,.6,.4],[0,.3,.7]];
      for(const h of [.4,1.25,2.5,4,6.75]){
        const args=[w,[[.3,-.4,0],[.2,.1,.1],[-.2,-.1,0]],[.1,.2,.3],h,-.5,.2];
        const a=support([0],...args),b=direct(...args);
        a.change.forEach((x,i)=>assert.ok(Math.abs(x-b.change[i])<1.e-8));
      }
      console.log(JSON.stringify([rates,support([0,1],w,w.map(a=>a.map(()=>0)),[.1,.2,.3],3,-.5,.11)]));
    """]))
    g,r=result
    x=np.array([[1,1,1,.5,.6,.3,0,0,0],np.array(g*3)*[.25,.20,.35,.5,.5,.5,.25,.3,.15],
                np.array(g*3)*[.5,.5,.5,.25,.3,.15,0,0,0]])
    y=x.T@np.linalg.solve(x@x.T+np.diag([.35**2,2*.016**2,2*.016**2]),[-1.1,.11,.11])
    np.testing.assert_allclose(r['change'],y[:3],atol=1.e-10)


def test_all_starts_and_paired_claims():
    for study,k in [(scores.study,'interval'),(bounded_start,'online')]:
        data=json.loads((study.ROOT/'results.json').read_text())
        g=data['groups']
        for role,r in g.items():
            assert len({(x['seed'],x['flex']) for x in r})==16
            assert data['scores'][role]==scores.summarize(r)
            if role in data['effects'][k]:
                assert data['effects'][k][role]==scores.paired.contrast(g[k],r)
