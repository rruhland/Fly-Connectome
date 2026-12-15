"""CL032 screen by earlier collision and displaced historical return."""
import json
import numpy as np
from .upper_access import ROOT,DATA,read,digest,phase
from . import archive_motor

STAGES = ('geometry','travel','drive','speed','free')


def summarize(w,check,ids,keep):
    seen = np.isfinite(w[:,:,0])
    assert np.all(seen[:,1:]<=seen[:,:-1])
    assert np.array_equal(np.isfinite(check[:,0]),seen[:,3])
    clear = seen[:,3]&(check[:,0]>=-.003)
    result = {name:int(mask[keep].sum()) for name,mask in zip(STAGES,seen.T,strict=True)}
    result.update(n=int(keep.sum()),clear=int(clear[keep].sum()),indices=ids[keep&clear].tolist(),
                  failed=ids[keep&~clear].tolist())
    return result


def report():
    meta = read(ROOT/'cases.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    with np.load(DATA) as d,np.load(phase.DATA) as p,np.load(archive_motor.DATA) as r:
        ids,a,w,check = (d[k] for k in ('index','anchor','windows','check'))
        np.testing.assert_array_equal(a,p['approach'][ids,1,0])
        displaced = r['win'][ids,0]&~p['win'][ids,1,0]
        y = p['win'][ids,1,0]
    assert len(ids)==27
    miss = a[:,18]==0
    assert miss.sum()==16
    assert np.all(np.isnan(w[:,1,:,0])|(w[:,1,:,0]<=a[:,0,None]-1/60))
    assert np.all(np.isnan(w[:,:,:,18])|(w[:,:,:,18]<=.065))
    assert np.all(np.isnan(w[:,:,3,19])|(w[:,:,3,19]<=w[:,:,3,20]))
    groups = dict(all=ids>=0,miss=miss,displaced=displaced,win=y,touched=~miss&~y)
    results = {label:{key:summarize(w[:,j],check[:,j],ids,mask) for key,mask in groups.items()}
               for j,label in enumerate(('any','earlier'))}
    errors = check[np.isfinite(check[...,0])]
    return dict(groups=results,advance=results['any']['miss']['clear']>=9 and
                results['earlier']['miss']['clear']>=6,cpu=meta['cpu'],
                max_error_m=float(errors[:,1].max()) if len(errors) else None,
                max_angle_deg=float(errors[:,2].max()) if len(errors) else None,
                archive=digest(archive_motor.DATA))


if __name__=='__main__':
    out = report()
    print(out['advance'],out['cpu'],out['max_error_m'],out['max_angle_deg'])
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for label,group in out['groups'].items():
        for key,row in group.items():
            print(label,key,*(row[n] for n in ('n',*STAGES,'clear')))
