"""CL115. Fixed movements versus per-arrival opportunity."""
from pathlib import Path
import numpy as np
from .vertical_drive import ROOT,DATA,OFFSETS,_read,_write,digest
from .lateral_score import compare


def coverage(y,ids):
    return [compare(y[:,0],v,ids) for v in [*y.T,y.any(1)]]


def report():
    path = ROOT/'checks.json'
    meta = _read(path)
    assert all(digest(k)==h for k,h in meta['pins'].items())
    with np.load(DATA) as f:
        d = dict(f)
    groups = {}
    for name,m in [('all',d['panel']>=0),('cl048',d['panel']==0),('cl064',d['panel']==1)]:
        w,a,ids = d['win'][m],d['approach'][m,4],d['index'][m]
        heights = 1000*(a[:,:,3]-a[:,:,6])
        pose = d['pose'][m,:,2]*1000
        groups[name] = dict(n=len(ids),contact=coverage(a[:,:,18]==1,ids),nominal=coverage(w[:,4],ids),
              endpoints=coverage(w[:,[0,4,8]].all(1),ids),all_nine=coverage(w.all(1),ids),
              shifts=w.sum((0,1)).tolist(),gap_mm=np.median(heights,axis=0).tolist(),
              gap_change_mm=np.median(heights-heights[:,:1],axis=0).tolist(),
              pose_change_mm=np.median(pose-pose[:,:1],axis=0).tolist())
    def extra(name):
        return len(groups[name]['all_nine'][-1]['gain'])
    ok = extra('all')>=3 and extra('cl048')>0 and extra('cl064')>0
    fixed = [k for k in range(1,len(OFFSETS)) if all(groups['all'][y][k]['gain'] and
                   not groups['all'][y][k]['loss'] for y in ('nominal','all_nine'))]
    return dict(advance=ok,fixed=fixed,groups=groups,cpu=meta['cpu'],calls=d['win'].size,
                offsets=OFFSETS.tolist(),pins={str(f.resolve().relative_to(Path.cwd())):digest(f)
                for f in (path,Path(__file__),Path(__file__).with_name('lateral_score.py'))})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k not in ('pins','groups')})
    for k,g in d['groups'].items():
        print(k,g)
