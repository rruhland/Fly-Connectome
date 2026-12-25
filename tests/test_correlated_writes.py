"""Reference calculation with an explicit time-by-time covariance matrix."""
import json
import subprocess

import numpy as np

from scripts.continual import correlated_writes as study


def test_decaying_action_prior_matches_gaussian_conditioning():
    rng = np.random.default_rng(1078)
    code = """
    const {Surface,lever}=require('./scripts/continual/face_response.cjs');
    const old=require('./scripts/continual/common_lift.cjs').coupled;
    const {read}=require('./scripts/continual/correlated_writes.cjs');
    const s=new Surface('encoder');
    const {z,examples}=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
    s.z=z;
    const samples=examples.map(a=>[read(s,...a,.65),read(s,...a,0),old(s,...a)]);
    process.stdout.write(JSON.stringify({lever,samples}));
    """
    examples = []
    z = rng.normal(size=35)
    for h in (.23,1.5,3.,5.3,8.9,12.):
        for n in (1,4):
            filters = rng.normal(0,.2,(n,8))
            examples.append([filters.tolist(),rng.normal(0,.25,(3,8)).tolist(),
                             rng.normal(0,.3,(3,8)).tolist(),[.3,.1,-.2],h,.3,.18])
    data = json.loads(subprocess.check_output(['node','-e',code],
                      input=json.dumps(dict(z=z.tolist(),examples=examples)),text=True))
    for args,(read,uncorrelated,old) in zip(examples,data['samples'],strict=True):
        for name in ('pending','change'):
            np.testing.assert_allclose(uncorrelated[name],old[name],atol=1.e-10)
        filters,w,history,angles,h,pitch,speed = args
        n = int(np.ceil(h))
        time = np.arange(n)
        rho = .65
        decay = rho**(time+1)
        cov = np.kron(np.eye(3),rho**np.abs(np.subtract.outer(time,time))-np.outer(decay,decay))
        prior = np.outer(np.array(history)[:,0],decay).ravel()
        responses = []
        for axis,lever in zip(w,data['lever'],strict=True):
            age = h-time
            angle = np.clip(age[:,None]-np.arange(8),0,1)@axis
            rates = []
            for filt in filters:
                values = np.convolve(axis,np.r_[1, np.zeros(8)]+np.diff([0,*filt,0]))
                rates.append(np.interp(age-.5,np.arange(-1,len(values)+1),np.r_[0,values,0])*.03*lever)
            responses.append(np.vstack([angle,*rates]))
        design = np.hstack(responses)
        target = np.array([pitch]+[speed]*len(filters))
        r = np.diag([.35**2]+[.016**2*len(filters)]*len(filters))
        np.testing.assert_allclose(read['pending'],old['pending']+design@prior,atol=1.e-10)
        updated = prior+cov@design.T@np.linalg.solve(r+design@cov@design.T,target-read['pending'])
        np.testing.assert_allclose(read['change'],updated[::n],atol=1.e-10)


def test_correlated_motion_gains_are_separate_from_play():
    d = json.loads((study.ROOT/'results.json').read_text())
    assert not d['passed']
    local = d['groups']['local']
    def wins(rows):
        return {m['seed'] for m in rows if m['active'][1:3]==[True,True]}
    assert len(wins(local))==7
    for k,v in d['groups'].items():
        assert wins(v)==wins(local)
        assert not d['prep'][k]['held'] and not d['prep'][k]['early']
    for comparator in ('carry','independent'):
        actual = d['motion'][comparator]['measured']
        assert actual['local']['fast']<actual[comparator]['fast']
