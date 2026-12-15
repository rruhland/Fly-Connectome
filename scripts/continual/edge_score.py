"""CL282. Align the observed blade to a single left jaw edge."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import ground_score as old,edge_views as views
from .edge_views import ROOT,digest,_read,_write
from .ground_score import visual,jaw,job,learner

ROLES = ('edge','two','horizontal','global','shuffle','cold','wins','faults','none')


def feature(blade,gripper):
    rows = np.flatnonzero(gripper.any(1))
    if not len(rows) or not blade.any():
        return np.nan
    mask = np.zeros_like(gripper)
    y = rows[0]+np.arange(25,65)
    y = y[y<len(mask)]
    left = gripper[y].argmax(1)
    use = left>0
    if use.sum()<20:
        return np.nan
    mask[y[use],left[use]] = True
    p,_ = jaw.ray.rays(mask)
    normal = np.linalg.eigh(p.T@p)[1][:,0]
    if normal[0]<0:
        normal = -normal
    p,w = jaw.ray.rays(blade)
    center = w@p
    center /= np.linalg.norm(center)
    tangent = normal-center*(normal@center)
    return .8*jaw.ray.angle(tangent,jaw.ray.axis(p,w,center),center)


def edges(folder,stage,files):
    records = []
    for k in range(3):
        d = job.native.checked(folder/f'{stage}-{k}.npz',files)
        records.append([feature(*np.unpackbits(m,axis=-1)) for m in d['masks']])
    return np.stack(records,axis=1)


def load(files):
    files.update(Path(v.__file__) for v in (views,old))
    files.add(Path(__file__))
    practice,x,y,f,z,ids,panels,_ = old.load(files)
    with patch.object(old,'ROOT',ROOT),patch.object(old.source,'schedule',views.schedule):
        newer,new_ids,groups,cpu = old.frames('test',files)
    np.testing.assert_array_equal(ids,new_ids)
    np.testing.assert_array_equal(groups,panels)
    a = edges(old.ROOT,'practice',files)
    b = edges(old.ROOT,'test',files)
    c = edges(ROOT,'test',files)
    return practice,x,y,f,z,newer,ids,panels,cpu,a,b,c


def fit(practice,x,y,f,a,role,n):
    values = x.copy()
    if role!='two':
        values[:,:,3] = a
    return old.fit(practice,values,y,f,role,n)[0]


def report():
    start = process_time()
    files = {ROOT/'PROTOCOL.md'}
    practice,x,y,f,z,newer,ids,panels,cpu,a,b,c = load(files)
    series = []
    for n in old.STAGES:
        scores = {}
        for role in ROLES:
            memory = fit(practice,x,y,f,a,role,n)
            key = {'two':newer[:,:,3],'horizontal':newer[:,:,2]}.get(role,c)
            pred = np.array([[np.argmax(memory.read(v)) for v in row] for row in key])
            correct = pred==np.arange(3)
            scores[role] = dict(correct=int(correct.sum()),by_sign=correct.sum(0).tolist(),
                    by_group=[int(correct[panels==k].sum()) for k in range(3)],
                    missing=int((~np.isfinite(key)).sum()),pred=pred.tolist())
            if role=='edge':
                old_pred = np.array([[np.argmax(memory.read(v)) for v in row] for row in b])
                scores[role]['paired'] = int((old_pred==np.arange(3)).sum())
        series.append(scores)
    full = series[-1]
    v = full['edge']
    passed = (min(np.array(v['by_sign'])/len(ids))>.70 and
              min(np.array(v['by_group'])/(3*np.bincount(panels)))>.70 and
              v['correct']>max(full[k]['correct'] for k in ('horizontal','two','none','global','shuffle')))
    return dict(passed=bool(passed),scores=series,launch=ids.tolist(),capture=cpu,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['passed'],d['cpu'],d['capture'])
    for role,v in d['scores'][-1].items():
        print(role,[w[role]['correct'] for w in d['scores']],v['by_sign'],v['by_group'],v['missing'],v.get('paired'))
