"""CL170. Paired changes on the original sweep and available alternatives."""
from pathlib import Path
import numpy as np
from . import lift_drive as job,drive_trials_score as study
from .lift_drive import ROOT,ROLES
from .drive_trials_score import _write,digest


def compare(mask,d,b):
    y = d['outcome'][mask,1:5]
    orig = b['outcome'][mask]
    h = d['approach'][mask,1:5,18]==1
    v = d['exit'][mask,1:5,2:5]
    def opportunities(x,z):
        prior = x[:,0]|z.any(1)
        union = x.any(1)|prior
        return dict(count=x.sum(0).tolist(),gained=(x&~x[:,0:1]).sum(0).tolist(),
                    lost=(~x&x[:,0:1]).sum(0).tolist(),prior=int(prior.sum()),
                    extra=int((union&~prior).sum()),union=int(union.sum()),
                    alternatives=int((x.any(1)&~x[:,0]).sum()))
    def paired(j):
        m = h[:,0]&h[:,j]&np.isfinite(v[:,[0,j]]).all((1,2))
        delta = v[m,j]-v[m,0]
        side = -np.sign(d['exit'][mask,1,5][m])
        return dict(n=len(delta),inward=float(np.median(side*delta[:,0])) if len(side) else None,
                    raised=int((delta[:,2]>0).sum()),unchanged=int((delta[:,1]==0).sum()),median=np.median(delta,axis=0).tolist() if len(delta) else None)
    return dict(n=int(mask.sum()),contact=h.sum(0).tolist(),lost=(~h&h[:,0:1]).sum(0).tolist(),
                velocity=[paired(j) for j in range(4)],legal=opportunities(y[:,:,0],orig[:,:,0]),
                stable=opportunities(y.all(2),orig.all(2)))


def report():
    d,b,cpu,files = study.load(job)
    prev,_,_,old = study.load(job.base)
    files.update(old)
    files.add(Path(__file__))
    for k in ('u','outcome','approach','exit'):
        np.testing.assert_array_equal(d[k][:,[0,1,-1]],prev[k][:,[0,1,-1]])
    miss = (b['observation'][:,3]>0)&(b['approach'][:,0,18]==0)
    assert miss.sum()==51
    sets = [d['panel']==0,d['panel']!=0]
    high = [compare(miss&x,d,b) for x in sets]
    def passed(j,axes):
        for g,need in zip(high,[2,1]):
            if g['stable']['count'][j]<g['stable']['count'][0]+need or 5*g['lost'][j]>g['contact'][0]:
                return False
            v = g['velocity'][j]['median']
            if v is None or any(v[k]<.15 for k in axes):
                return False
        return True
    return dict(roles=ROLES,high=high,all=[compare(x,d,b) for x in sets],cpu=cpu,
                passed={ROLES[j]:passed(j,k) for j,k in [(1,[2]),(2,[1]),(3,[1,2])]},
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'])
    for a in r['high']+r['all']:
        print(a['n'],a['contact'],a['lost'],a['legal'],a['stable'])
        print(np.round([v['median'] for v in a['velocity']],3))
