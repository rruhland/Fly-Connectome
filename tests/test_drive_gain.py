from hashlib import sha256
import subprocess
import json
import numpy as np
from scripts.continual import drive_gain_score as audit, desk_play_fit as fit

study=audit.study


def test_delivered_references_and_private_mechanics():
    js="""
    const {plant}=require('./scripts/continual/drive_gain.cjs');
    const {wrap}=require('./scripts/continual/lift_interval.cjs');
    const tape=JSON.parse(require('fs').readFileSync(0,'utf8'));
    const policy=issued=>({issued});
    const models=[plant(policy,0,false),plant(policy,0,true),plant(policy,1,false),
                  plant(policy,1,true),wrap(policy,1,false)];
    console.log(JSON.stringify(models.map(step=>tape.map(step))));
    """
    x=np.arange(60)[:,None]*np.array([.13,.38,.16,.24,.19])
    target=np.rint(10*np.sin(x))*360/4096
    runs=json.loads(subprocess.check_output(['node','-e',js],text=True,input=json.dumps(target.tolist())))
    normalized=fit.base.response(target[:,1:4],fit.GAIN,False)
    assert runs[2]==runs[4]
    for row in runs:
        np.testing.assert_array_equal(target,[v['issued'] for v in row])
    for run,expected in zip(runs[:2],[normalized,normalized*fit.GAIN[:,-1]],strict=True):
        np.testing.assert_allclose(np.array([v['measured'][1:4] for v in run]),expected,atol=1e-11,rtol=0)
    a,b,c,d,_=runs
    for t in range(len(a)):
        assert c[t]['events']==d[t]['events']
        np.testing.assert_allclose(np.subtract(c[t]['measured'],a[t]['measured']),
                                   np.subtract(d[t]['measured'],b[t]['measured']),rtol=0,atol=1e-11)


def test_first_offer_comparisons():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert all(sha256(study.Path(p).read_bytes()).hexdigest()==digest for p,digest in d['hashes'].items())
    assert all(d[k]==v for k,v in audit.grade(d['groups'],d['waits']).items())
    assert all(len(x)==12 for x in d['groups'].values())
    assert all(len(x)==4 for x in d['waits'].values())
    assert not sum(x['updates'] for x in d['groups']['frozen'])
    assert sum(x['updates'] for x in d['groups']['learn'])>0
