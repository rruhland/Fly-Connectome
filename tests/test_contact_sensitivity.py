from hashlib import sha256
import json
from pathlib import Path
import subprocess
import numpy as np
from scripts.continual import contact_sensitivity_score as score


def test_local_targets_and_decoupled_readout():
    script="""
    const {difference,direct}=require('./scripts/continual/contact_sensitivity.cjs');
    const {coupled}=require('./scripts/continual/common_lift.cjs');
    const {Surface}=require('./scripts/continual/face_response.cjs');
    const bank=require('./artifacts/cl758_table_tool/prior.json');
    const a=new Surface('encoder');
    for(let i=0;i<30;i++) a.add(i/30,[Math.sin(i),0,Math.cos(i)],[]);
    const rows=[1,2,3].map(i=>Array.from({length:8},(_,j)=>Math.sin(3*i+j)/5));
    const trials=[.18,1.22,3.5,7,10.3].map(h=>{
      const args=[a,bank,rows,rows,[1.3,-2.,.4],h,.2,.15];
      return [coupled(...args).change,direct(...args,-.14,0).change];
    });
    const delta=['fall','phase','flat'].map(k=>difference(k,-1/9,.2,-1.2).delta);
    console.log(JSON.stringify([trials,delta]));
    """
    trials,(fall,phase,flat)=json.loads(subprocess.check_output(['node','-e',script]))
    for a,b in trials:
        np.testing.assert_allclose(a,b,rtol=0,atol=1.e-12)
    assert fall<flat==0<phase
    assert np.isclose(phase,-fall/6)


def test_scores_and_paired_starts():
    d=json.loads((score.ROOT/'results.json').read_text())
    assert all(sha256(Path(k).read_bytes()).hexdigest()==v for k,v in d['hashes'].items())
    old=json.loads((score.run.ROOT/'results.json').read_text())
    assert d['scores']['play']==old['scores']['play']
    for k in score.study.ROLES:
        assert len(d['groups'][k])==12 and len(d['waits'][k])==6
        assert [r['gate'] for r in d['groups'][k]]==[r['gate'] for r in old['groups']['play']]
    assert all(d[k]==v for k,v in score.grade(d['groups'],d['waits'],d['holds']).items())
