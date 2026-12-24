import json
from hashlib import sha256
import subprocess
import numpy as np
from scripts.continual import fixed_direction as study


def test_orientation_independent_of_first_excursion():
    js="""
    const {plant}=require('./scripts/continual/drive_gain.cjs');
    const zero=[0,0,0,0,0];
    const command=[0,1,0,0,0];
    const result=[];
    for(const direction of [0,1]) for(const first of [1,-1]) {
      const step=plant(issued=>({issued}),1,true,direction);
      for(let i=0;i<20;i++) step([0,first,0,0,0]);
      for(let i=0;i<30;i++) step(zero);
      result.push(Array.from({length:16},()=>step(command).measured));
    }
    console.log(JSON.stringify(result));
    """
    a,b,c,d=np.array(json.loads(subprocess.check_output(['node','-e',js],text=True)))
    assert abs(a-b).max()>.1
    np.testing.assert_allclose(a,c,atol=1e-12,rtol=0)
    np.testing.assert_allclose(c,d,atol=1e-12,rtol=0)


def test_matched_prep_and_scores():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert all(sha256(study.Path(p).read_bytes()).hexdigest()==digest for p,digest in d['hashes'].items())
    assert all(v==d[k] for k,v in study.prior.grade(d['groups'],d['waits']).items())
    for g in range(4):
        for r,args in zip(study.study.sim.play.read(study.path(g)),study.cases(g),strict=True):
            assert r['estimate']==args[-1] and r['role']==args[-2]
            assert len(r['prefix']['prep'])==30
            if r['role']=='learn':
                assert r['estimate']==0 and not any(r['prefix']['origin'])
    assert d['passed'] and d['effects']['learn']['net']==4
