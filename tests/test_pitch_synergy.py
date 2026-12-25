import json
import subprocess
import numpy as np
import pytest
from scripts.continual import pitch_synergy as run


def test_coordination_invariant_to_units():
    x = np.array(json.loads(run.TABLE.read_text())['goals'])
    a = run.fit(x)
    b = run.fit(x*[2.,.5,4.])
    for k in run.ROLES:
        c = a[k]
        np.testing.assert_allclose(c,b[k])
        np.testing.assert_allclose(np.diag(c),1)
        assert np.linalg.eigvalsh(c).min()>0
    assert np.isclose(np.sum(a['table']),np.sum(a['pooled']))
    assert not np.allclose(a['table'],a['pooled'])
    with pytest.raises(ValueError):
        run.fit(x*[1,0,1])


def test_identity_recovers_original_readout():
    code = """
    const original=require('./scripts/continual/common_lift.cjs').coupled;
    const {read}=require('./scripts/continual/pitch_synergy.cjs');
    const {Surface}=require('./scripts/continual/face_response.cjs');
    const bank=require('./artifacts/cl758_table_tool/prior.json');
    const s=new Surface("encoder");
    for(let i=0;i<20;i++)s.add(i/30,[i*.025,-i*.02,i*.1],[]);
    const w=[0,1,2].map(i=>[.03+i*.01,.2,.5,.21,.02,.01,.01,0]);
    const u=w.map(v=>v.map(x=>-x*.75));
    const args=[s,bank,w,u,[.5,-.1,.3],5.9,.8,.25];
    const a=original(...args),b=read(...args,[[1,0,0],[0,1,0],[0,0,1]]);
    console.log(JSON.stringify([a,b]));
    """
    a,b = json.loads(subprocess.check_output(['node','-e',code],text=True))
    for field in ('pending','change'):
        np.testing.assert_allclose(a[field],b[field],rtol=0,atol=1.e-12)
