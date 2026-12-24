import json
from pathlib import Path
import subprocess
import numpy as np
from scripts.continual import response_controls_score as check

study=check.study


def test_taps_use_only_prior_deliveries_and_public_quantization():
    ticks=[dict(issued=[0,0,0,0,0],measured=[0,0,0,0,0]) for _ in range(6)]
    ticks[1]['issued'][1]=study.STEP
    ticks[2]['measured'][1]=.54*study.STEP
    x,y=study.history(ticks)
    np.testing.assert_allclose(x[1,0]/study.STEP,[1,0,0,0,0,0,0,0])
    np.testing.assert_allclose(x[2,0]/study.STEP,[-1,1,0,0,0,0,0,0])
    np.testing.assert_allclose(y[:,0]/study.STEP,[0,1,-1,0,0])
    assert not x[:,1:].any() and not y[:,1:].any()


def test_confidence_uses_only_input_geometry():
    code="""
    const {Motion}=require('./scripts/continual/motion_credit.cjs');
    const {install}=require('./scripts/continual/response_controls.cjs');
    const template=require('./artifacts/cl851_response_controls/donor.json').taps;
    const prober=(variant,sign)=>{
      const m=new Motion();
      install({tracks:[m]},variant,template);
      for(let i=0;i<13;i++) {
        m.observe(sign*i*.17,true);
        m.accept(.2*Math.sin(i));
      }
      return {a:m.A,w:m.weights};
    };
    console.log(JSON.stringify(['carry','confidence','fixed'].map(k=>[prober(k,1),prober(k,-1)])));
    """
    original,confidence,fixed=json.loads(subprocess.check_output(['node','-e',code]))
    assert original[0]['a']==confidence[0]['a']
    assert original[0]['w']!=original[1]['w']
    assert confidence[0]==confidence[1] and fixed[0]==fixed[1]
    assert fixed[0]['w']==study.donor()['taps'][0]!=confidence[0]['w']
    gram=np.array(original[0]['a'])
    tgt=np.linalg.solve(gram,(gram-.25*np.eye(8))@fixed[0]['w']+.25*study.PRIOR)
    np.testing.assert_allclose(confidence[0]['w'],tgt,rtol=0,atol=1.e-12)


def test_frozen_and_live_replay_and_scores():
    data=json.loads((study.ROOT/'results.json').read_text())
    assert all(study.run.base.digest(Path(k))==v for k,v in data['hashes'].items())
    assert study.donor()==json.loads((study.ROOT/'donor.json').read_text())
    prev=json.loads(study.SOURCE.read_text())
    for k in check.ROLES:
        assert len(data['groups'][k])==12 and len(data['waits'][k])==4
        if k in study.BASE:
            assert data['scores'][k]==prev['scores'][k]
    assert all(data[k]==v for k,v in check.grade(data['groups'],data['waits'],data['holds']).items())
