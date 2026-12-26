"""CL1593. Do equal movement endpoints produce the same joint pose in the arm?"""
import json
from pathlib import Path
from time import process_time

import numpy as np

from .drive_swap_score import ROOT,archive,model

LIMITS = Path('artifacts/cl242_recall_games/motor.npz')


def sample(row,role,limits):
    indices = (0,role)
    c = np.asarray(row['codes'])[list(indices)]
    np.testing.assert_array_equal(c[0,:5],c[1,:5])
    assert c[0,10]==c[1,10]
    t = max(7.,60*row['f'][2]+c[0,10])
    k = int(t)
    n = min(row['steps'][i] for i in indices)
    if k+1>=n or k<2:
        return None
    u = np.array([row['rates'][i][:k+1] for i in indices])
    q = np.array([row['q'][i][:k+2] for i in indices])
    step,lo,hi = limits[:,:5]
    path = np.empty_like(q)
    path[:,0] = row['ref']
    for j in range(k+1):
        path[:,j+1] = np.clip(path[:,j]+step*u[:,j],lo,hi)
    def compare(values):
        at = values[:,k]+(t-k)*(values[:,k+1]-values[:,k])
        return float(np.linalg.norm(at[0]-at[1]))
    def incoming(values):
        # Average over the preceding two complete reads at the whole forecast clock.
        slope = 30.*(values[:,k]-values[:,k-2])
        return float(np.linalg.norm(slope[0]-slope[1]))
    return dict(id=row['id'],leg=row['leg'],role=model.ROLES[role][1],clock=t,pose=compare(q),
        reference=compare(path),rate=incoming(q),requested=incoming(path),
        saved=not row['wins'][0][0] and row['wins'][0][role])


def run():
    start = process_time()
    path = ROOT/'trials.json.gz'
    data = archive.read(path)
    with np.load(LIMITS) as a:
        limits = a['limits']
    groups = {}
    for role in (1,2):
        rows = [d for r in data['rows'] if (d:=sample(r,role,limits)) is not None]
        groups[model.ROLES[role][1]] = dict(n=len(rows),saves=[r for r in rows if r['saved']],
            **{name:float(np.median([r[name] for r in rows])) for name in ('pose','reference','rate','requested')})
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p)
            for p in (path,LIMITS,Path(__file__),Path(model.__file__))}
    result = dict(groups=groups,pins=pins,cpu=process_time()-start)
    (ROOT/'delivery.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(groups,result['cpu'])


if __name__=='__main__':
    run()
