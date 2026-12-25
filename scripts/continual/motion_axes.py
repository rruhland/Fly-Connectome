"""CL1004. Learn informative empty movements from observed joint and image changes."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

import numpy as np

from . import stroke_view as earlier
from .flight_lessons_score import digest,load

ROOT = Path('artifacts/cl1004_motion_axes')
MODES = ('learned','opposite','permuted')
STEP = earlier.table.STEP


def train(records):
    x,y = [],[]
    for views,q in records:
        if min(map(len,views))<3:
            continue
        packets = np.array([np.median(v,axis=0) for v in views])
        d = packets[1:,:2]-packets[0,:2]
        angle = np.radians(packets[0,2])
        c,s = np.cos(angle),np.sin(angle)
        x.extend(np.subtract(q[1:],q[0]))
        y.extend(d@np.array([[c,-s],[s,c]])/packets[0,4])
    fit = np.linalg.lstsq(x,y,rcond=None)[0]
    u,s,_ = np.linalg.svd(fit,full_matrices=False)
    axes = u.T*np.sign(-u[1,:,None])
    return dict(n=len(x),map=fit.tolist(),values=s.tolist(),
                axes=np.rint(30*axes/abs(axes).max(axis=1,keepdims=True)).astype(int).tolist())


def commands(axes,mode):
    a,b = np.array(axes)
    if mode=='opposite':
        b = -a
    elif mode=='permuted':
        order = np.random.default_rng(1004).permutation(5)
        a,b = a[order],b[order]
    else:
        assert mode=='learned'
    u = [np.zeros(5)]*10
    stops = [len(u)]
    for target,n in ((a,24),(b,46)):
        x = u[-1]
        for t in np.arange(1,n+1)/n:
            u.append(np.rint(x+(target-x)*t*t*(3-2*t)))
        u.extend([u[-1]]*15)
        stops.append(len(u))
    assert abs(np.diff(u,axis=0)).max()<=2 and np.abs(u).max()<=30
    return STEP*np.array(u),stops


def observe(args):
    i,model = args
    records = {}
    configuration = earlier.scene.configuration
    def unseen(index,panel):
        return configuration(index+100,panel)
    original_cost = earlier.scene.cost
    def with_motion(data):
        q = np.array([t['measured'] for t in data['trace'][-5:]])
        return dict(original_cost(data),late=float(abs(q-q[-1]).max()))
    with patch.object(earlier.scene,'configuration',unseen),patch.object(earlier.scene,'cost',with_motion):
        for mode in MODES:
            with patch.object(earlier,'commands',lambda g,j:commands(model['axes'],mode)):
                r = earlier.capture(i)
            start = process_time()
            r['pred'] = earlier.predict(r['views'],r['poses'])
            r['cpu'] += process_time()-start
            records[mode] = r
    return records


def grade(rows):
    errors = {}
    for group in rows:
        assert len({(r['seed'],r['angle'],r['panel']) for r in group.values()})==1
        assert all(r['views'][0]==group['learned']['views'][0] for r in group.values())
    for k in (*MODES,'first','second','static','zero'):
        v = [group[k if k in MODES else 'learned'] for group in rows]
        errors[k] = np.array([abs(r['angle']-r['pred'].get(k,0.)) if k not in MODES
                              else abs(r['angle']-r['pred']['both']) for r in v])
    scores = {}
    for k,e in errors.items():
        delta = e-errors['learned']
        scores[k] = dict(mae=float(e.mean()),within=int(sum(e<=1)),above=int(sum(e>2)),peak=float(e.max()),
                         shifted=float(e[::2].mean()),wide=float(e[1::2].mean()),
                         trimmed=float((delta.sum()-max(delta))/(len(e)-1)))
    movement = {}
    for k in MODES:
        rows_k = [d[k] for d in rows]
        # Last five frames are inside the final hold. CL896 hold covers 25,
        # including the end of the ramp, so report that statistic separately.
        movement[k] = dict(missing=sum(min(map(len,r['views']))<3 for r in rows_k),
                           peak=max(r['cost']['peak'] for r in rows_k),
                           late=max(r['cost']['late'] for r in rows_k),
                           final=max(r['cost']['final'] for r in rows_k),
                           **{a:median(r['cost'][a] for r in rows_k) for a in
                              ('seconds','travel','command','peak_step','jerk_per_speed','hold')})
    a = scores['learned']
    checks = dict(precision=a['mae']<1 and a['within']>=18 and not a['above'],
                  advantage=all(a['mae']<=.9*scores[k]['mae'] and scores[k]['trimmed']>0
                                for k in ('first','second','opposite','permuted')))
    return dict(scores=scores,movement=movement,checks=checks)


def main():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(earlier.__file__),earlier.SCRIPT}
    old = load(earlier.ROOT/'results.json',files)
    files.update(map(Path,old['pins']))
    model = train((r['views'],r['q']) for r in old['rows'])
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(observe,[(i,model) for i in range(24)]))
    result = grade(rows)
    print(model,result)
    result.update(model=model,rows=rows,cpu=sum(r['cpu'] for g in rows for r in g.values())+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
