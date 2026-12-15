"""CL239. Native coverage, paired losses, and scheduled motion error."""
from pathlib import Path
from time import process_time
import numpy as np
from . import workspace_motor as job,intercept_depth_score as summary,path_response as skill
from .workspace_motor import ROOT,native,history,digest,_read,_write,prior,stand


def load(files):
    z,r,cuts = job.load(files)
    cpu = 0.
    parts = []
    for k in range(4):
        f = ROOT/f'trial-{k}.npz'
        parts.append(native.checked(f,files))
        cpu += _read(f.with_suffix('.json'))['cpu']
    order = np.argsort(np.concatenate([p['index'] for p in parts]))
    d = {k:np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
    np.testing.assert_array_equal(d['index'],np.arange(62))
    assert not d['outcome'][~np.isfinite(r[...,0])].any()
    return z,r,cuts,d,cpu


def motion(arm,r,q):
    ok = np.isfinite(r[...,0])
    current = np.full((*ok.shape,5),np.nan)
    for i,h in zip(*np.where(ok)):
        current[i,h] = skill.interpolate(q[i,h],r[i,h,0]*60)
    available = np.isfinite(current).all(2)
    measured = arm.pose(current[available])
    delta = measured[:,:3]-r[available,12:15]
    error = 1000*np.linalg.norm(delta,axis=1)
    normal = np.arccos(np.clip(np.abs((measured[:,3:]*r[available,15:18]).sum(1)),0.,1.))
    close = np.zeros_like(ok)
    close[available] = (error<=30.)&(normal<=.10)
    return dict(available=int(available.sum()),center=np.percentile(error,[25,50,75,90]).tolist(),
                angle=np.percentile(normal,[25,50,75,90]).tolist(),close=int(close.sum()),
                close_inputs=np.flatnonzero(close.any(1)).tolist())


def report():
    from scripts.experimental import tt1065_rotary_transfer as kine
    files = {ROOT/'PROTOCOL.md',Path(__file__),kine.MODEL}
    files.update(Path(o.__file__) for o in (native,history,history.trial,job,job.audit,job.audit.trial,
                                            summary,skill,kine,stand,prior))
    start = process_time()
    z,r,cuts,d,cpu = load(files)
    arm = kine.Arm()
    arm.coef[:3,0] += stand.DELTA
    ids = d['index']
    known = z['outcome'][:,:4]
    low = prior.selected(z['forecast'])
    rows = {}
    for h,name in enumerate(('restricted','wider')):
        a,y = d['approach'][:,h],d['outcome'][:,h]
        hit = a[...,18]==1
        row = summary.measure(ids,z['launch'],y,hit,a[...,2],known)
        row.pop('contact_depth')
        row.update(actions=int(np.isfinite(r[:,h,:,0]).sum()),paid=int(y[...,0].sum()),
                   first=int(y[:,0,0].sum()),first_stable=int(y[:,0].all(1).sum()),
                   stable_actions=int(y.all(2).sum()),motion=motion(arm,r[:,h],d['q'][:,h]),
                   low_legal=ids[low&y[...,0].any(1)].tolist(),low_stable=ids[low&y.all(2).any(1)].tolist(),
                   uncovered_contact=ids[~known[...,0].any(1)&hit.any(1)].tolist())
        rows[name] = row
    n,m = [len(v['new_launches']) for v in rows.values()]
    return dict(**rows,advance=m>=2 and m>n,cpu=cpu+process_time()-start,
         branches=int((d['nominal']+d['perturbed']).sum()),
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['branches'],r['cpu'])
    for k in ('restricted','wider'):
        print(k,r[k])
