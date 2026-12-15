"""CL172. Grading actual speed, preserved contacts and displaced returns."""
from pathlib import Path
import numpy as np
from . import flex_drive as job,lift_drive_score as prior
from .lift_drive_score import study,digest,_write
from .flex_drive import ROOT


def pair(d,b,i,j,k):
    a = d['approach'][i]
    ref = a[:,j,18]==1
    new = a[:,k,18]==1
    common = ref&new
    p = d['pre'][i][common]
    n = a[common,:,7:10]*np.sign(a[common,:,8:9])
    speed = (p[:,:,6:9]*n).sum(2)
    v = d['exit'][i][common,:,2:5]
    pos = a[common,:,10:15]-d['q'][i][common]
    clock = 60*a[common,:,0]-(14-b['start_pad'][i][common,None])-.125-d['clock'][i][common]
    y = d['outcome'][i]
    def med(x):
        return np.median(x,axis=0).tolist() if common.any() else None
    def effects(x):
        return dict(before=int(x[:,j].sum()),after=int(x[:,k].sum()),
                    gains=int((x[:,k]&~x[:,j]).sum()),losses=int((~x[:,k]&x[:,j]).sum()))
    return dict(n=len(a),contacts=[int(v.sum()) for v in (ref,new,common,ref&~new)],
                normal_speed=med(speed[:,k]-speed[:,j]),surface_forward=med(p[:,k,7]-p[:,j,7]),
                exit_change=med(v[:,k]-v[:,j]),error=[med(abs(pos[:,v])) for v in (j,k)],
                timing=[med(clock[:,v]) for v in (j,k)],legal=effects(y[:,:,0]),stable=effects(y.all(2)))


def report():
    d,b,cpu,files = study.load(job)
    earlier,_,_,old = study.load(job.base)
    files.update(old)
    files.update(Path(o.__file__) for o in (job.base.base,prior))
    files.add(Path(__file__))
    for key in ('u','approach','outcome','exit','pre'):
        np.testing.assert_array_equal(d[key][:,[0,1,2,-1]],earlier[key][:,[0,1,2,-1]])
    miss = (b['observation'][:,3]>0)&(b['approach'][:,0,18]==0)
    groups = []
    for panel in (0,1):
        all_rows = d['panel']==panel
        high = all_rows&miss
        checks = {}
        for j,k in ((1,3),(2,4)):
            r = pair(d,b,high,j,k)
            r['passed'] = (r['stable']['after']-r['stable']['before']>=2-panel and
                           r['contacts'][2]>=.75*r['contacts'][0] and r['exit_change'][1]>=.15)
            checks[job.ROLES[k-1]] = r
        # Include CL170's other available actions when counting new opportunities.
        old_y = np.concatenate([b['outcome'],earlier['outcome'][:,1:5]],axis=1)
        union = dict(b,outcome=old_y)
        groups.append(dict(checks=checks,high=prior.compare(high,d,union),all=prior.compare(all_rows,d,union)))
    passed = {k:all(g['checks'][k]['passed'] for g in groups) for k in checks}
    return dict(passed=passed,groups=groups,cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'])
    for g in r['groups']:
        for k,v in g['checks'].items():
            print(k,v)
        print(g['all']['stable'])
