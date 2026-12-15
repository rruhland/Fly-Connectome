"""CL250. Compare the blade's orientation against its own gripper or the image."""
from pathlib import Path
from time import process_time
import numpy as np
from . import jaw_context as views, context_view_score as compare
from .jaw_context import ROOT,base,job,jaw,digest,_read,_write

CUES = ('pixels','solid','horizontal','relative')


def features(blade,gripper):
    shape = compare.blade_shape.features(blade)
    if shape is None:
        return np.full(4,np.nan)
    p,w = jaw.ray.rays(blade)
    center = w@p
    center /= np.linalg.norm(center)
    axis = jaw.ray.axis(p,w,center)
    def orientation(reference):
        tangent = reference-center*(reference@center)
        if np.linalg.norm(tangent)<1.e-6:
            return np.nan
        return np.exp(.8*jaw.ray.angle(tangent,axis,center))
    edges = jaw.edges(gripper)
    relative = np.nan if edges is None else orientation(jaw.basis(edges)[:,0])
    return np.array([*shape[:2],orientation(np.array([1.,0.,0.])),relative])


def report():
    start = process_time()
    meta = compare.old.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',meta}
    files.update(Path(o.__file__) for o in (views,views.render,compare,compare.blade_shape,base,job,
             jaw,jaw.ray,compare.old,compare.old.score,compare.old.agent,compare.old.agent.motor))
    ref = _read(meta)
    assert all(digest(k)==v for k,v in ref['pins'].items())
    tests,train,_ = base.load(files)
    model = compare.old.agent.motor.Practice(train['forecast'],train['award'])
    rows = []
    cpu = 0.
    for slot,t in enumerate(tests):
        path = ROOT/f'views-{slot}.npz'
        data = job.native.checked(path,files)
        cpu += _read(path.with_suffix('.json'))['cpu']
        np.testing.assert_array_equal(data['poses'],views.schedule(t['launch']))
        np.testing.assert_array_equal(data['index'],t['index'])
        rows.append([features(*[np.unpackbits(r,axis=-1) for r in (b,g)])
                     for b,g in zip(data['mask'][:,1],data['jaws'],strict=True)])
    x = np.array(rows)
    scores = {k:[{name:compare.series(tests,model,g,x[:,:,j],items) for name,items in p.items()}
              for g,p in enumerate(ref['schedules'])] for j,k in enumerate(CUES)}
    def passed(k):
        for g,p in enumerate(scores[k]):
            if sum(z['fp'] for z in p.values())>=sum(z['fp'] for z in scores['pixels'][g].values()):
                return False
            if any(z['tp']!=z['n'] for z in p.values()):
                return False
            if p['back']['full']['legal']<sum(ref['summary'][g]['back']['full']['blocks'])-1:
                return False
        return True
    return dict(scores=scores,passed={k:passed(k) for k in CUES[1:]},
        missing=np.isnan(x).sum((0,1)).tolist(),cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    result = report()
    _write(ROOT/'results.json',result)
    print(result['passed'],result['missing'],result['cpu'])
    for k,panels in result['scores'].items():
        for p in panels:
            b = p['back']
            print(k,sum(r['tp'] for r in p.values()),sum(r['fp'] for r in p.values()),
                 [b[r]['legal'] for r in ('full','forget','cold','wins','faults','plain')],
                 [b[r]['revisit']['legal'] for r in ('full','forget')],p['fixed']['full']['legal'],
                 p['unchanged']['full']['legal'])
