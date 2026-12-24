import json
import subprocess
from math import ceil
import numpy as np
from scripts.continual import third_speed as study


def test_late_requests_and_reachable_cases():
    data=json.loads((study.ROOT/'results.json').read_text())
    assert data['waits']==16 and len(data['rows'])==96
    assert study.grade(data['rows'])==data['scores']
    s=data['scores']['carry']['gained']
    assert (s['n'],s['reached'],s['request']['late'])==(7,6,6)
    assert [s[k]['possible'] for k in ('at_start','request','confirm')]==[4,1,0]
    assert s['request']['free']==4


def test_forecast_against_js_effects():
    requests=[]
    for r in study.sim.play.read(study.study.path(0)):
        trajectory=np.array([v['issued'][1:4] for v in r['trace']])
        du=np.diff(trajectory,axis=0,prepend=0.)
        for i,v in enumerate(r['trace']):
            a=v['readout']
            if a and i+ceil(a['h'])<=len(du):
                requests.append([a,du[i:i+ceil(a['h'])].tolist()])
    assert len(requests)>100
    js="""
    const {effects}=require('./scripts/continual/joint_moments.cjs');
    const {lever}=require('./scripts/continual/face_response.cjs');
    const {derivative}=require('./scripts/continual/face_policy.cjs');
    const bank=require('./artifacts/cl758_table_tool/prior.json');
    const req=JSON.parse(require('fs').readFileSync(0,'utf8'));
    const result=req.map(([a,du])=>bank.map((b,j)=>{
      let speed=a.pending[j+1];
      a.weights.forEach((w,i)=>{
        const coeff=derivative(b),kernel=Array(coeff.length+w.length-1).fill(0);
        coeff.forEach((x,k)=>w.forEach((y,l)=>kernel[k+l]+=x*y));
        du.forEach((row,k)=>speed+=effects(kernel,a.h-k)[1]*lever[i]*.030*row[i]);
      });
      return speed*1000;
    }));
    process.stdout.write(JSON.stringify(result));
    """
    js_values=json.loads(subprocess.check_output(['node','-e',js],input=json.dumps(requests),text=True))
    for (a,u),values in zip(requests,js_values,strict=True):
        got=study.predicted(a,np.array(u))
        np.testing.assert_allclose([got[k] for k in ('estimate','minimum','maximum')],
                                   [np.mean(values),min(values),max(values)],rtol=0,atol=1e-9)
