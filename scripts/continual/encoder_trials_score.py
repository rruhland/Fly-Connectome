"""CL176. Separate commanded, measured scheduled and actual collision effects."""
from pathlib import Path
import numpy as np
from . import encoder_trials as trial
from .encoder_trials import learner,DATA,ROOT,ROLES,digest,_read,_write


def rebuild(z):
    f = learner.Fit()
    estimated = {}
    for i,(cmd,q,n) in enumerate(zip(z['training_commands'],z['training_q'],z['training_used'],strict=True),1):
        assert f.observe(cmd,q[:,:,1:4])==n
        if i in learner.SIZES:
            pulse = learner.inverse(f.response())
            np.testing.assert_allclose(pulse,z['policies'][learner.SIZES.index(i)],atol=1.e-10)
            estimated[str(i)] = (pulse.ravel()@f.response()).tolist()
    return estimated


def grade(z,mask,k):
    a = z['approach'][mask]
    pre = z['pre'][mask]
    q = z['q'][mask,:,:,1:4]
    cmd = z['commands'][mask]
    shared = a[:,k,18]==1
    visible = np.isfinite(q[:,[0,k]]).all((1,2,3))
    assert (a[:,0,18]==1).all()
    n = a[:,:,7:10]*np.sign(a[:,:,8:9])
    speed = (pre[:,:,6:9]*n).sum(2)
    v = z['exit'][mask,:,2:5]
    def med(x,ix=shared):
        return np.median(x[ix],axis=0).tolist() if ix.any() else None
    center = np.linalg.norm(a[:,k,4:7]-a[:,0,4:7],axis=1)
    angle = np.arccos(np.clip(np.sum(n[:,k]*n[:,0],axis=1),-1,1))
    drift = q[:,k,1]-q[:,0,1]
    delta = 60*(drift-q[:,k,0]+q[:,0,0])
    loss = np.linalg.norm(np.c_[100*drift,delta-1.],axis=1)
    def contrast(y):
        m,o = y[:,k],y[:,0]
        return dict(count=int(m.sum()),gains=int((m&~o).sum()),losses=int((o&~m).sum()),
                    net=int(m.sum()-o.sum()))
    y = z['outcome'][mask]
    stable = contrast(y.all(2))
    change = med(speed[:,k]-speed[:,0])
    displacement,orientation = med(center),med(angle)
    ok = (shared.mean()>=.8 and change>=.10 and displacement<=.012 and orientation<.06 and stable['net']>=0)
    return dict(n=len(a),hit=int(shared.sum()),missing=int((~visible).sum()),position=med(abs(drift),visible),
                changed=int((abs(cmd[:,k]-cmd[:,0])>1.e-10).any((1,2)).sum()),rate=med(delta,visible),
                objective=med(loss,visible),normal=change,center=displacement,angle=orientation,
                exit=med(v[:,k]-v[:,0]),legal=contrast(y[:,:,0]),stable=stable,limits=bool(ok))


def report():
    meta = ROOT/'checks.json'
    receipt = _read(meta)
    assert all(digest(k)==v for k,v in receipt['pins'].items())
    d,b,ix,practice,files = trial.archives()
    with np.load(DATA) as f:
        z = dict(f)
    np.testing.assert_array_equal(z['index'],ix)
    np.testing.assert_array_equal(z['practice'],practice)
    estimated = rebuild(z)
    for j,i in enumerate(ix):
        t = trial.LEAD+round(d['clock'][i,1])
        moves = learner.interventions(d['u'][i,1],t,z['stride'],z['policies'])
        moves[1] = d['u'][i,3]
        np.testing.assert_array_equal(moves[:,t-learner.N:t,1:4],z['commands'][j])
    groups = [{role:grade(z,d['panel'][ix]==p,k) for k,role in enumerate(ROLES)} for p in (0,1)]
    passed = {r:all(g[r]['limits'] for g in groups) and sum(g[r]['stable']['net'] for g in groups)>0
              for r in ROLES[1:]}
    files.update([Path(__file__),Path(learner.__file__),Path(trial.__file__),DATA,meta])
    return dict(passed=passed,groups=groups,expected=estimated,used=z['training_used'].tolist(),
                practice=d['launch'][practice].tolist(),evaluation=d['launch'][ix].tolist(),cpu=receipt['cpu'],
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['used'],r['cpu'])
    for k,v in r['expected'].items():
        print(k,np.round(v,4))
    for g in r['groups']:
        for k,v in g.items():
            print(k,v['hit'],v['changed'],np.round([v[x] for x in ('objective','normal','center','angle')],4),
                  np.round(v['rate'],3),v['legal']['count'],v['stable']['count'])
