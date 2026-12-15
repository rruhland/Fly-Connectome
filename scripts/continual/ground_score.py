"""CL281. Held-out perception, inputs and camera perturbations."""
from pathlib import Path
from time import process_time
import numpy as np
from . import ground_views as source,ground_wrist as learner,tool_memory as tool
from .ground_views import ROOT,job,visual,jaw,camera,digest,_read,_write

ROLES = (*visual.CUES,'none','global','wins','faults','cold','shuffle')
STAGES = (4,16,52)


def frames(stage,files):
    images = []
    cpu = 0.
    for slot in range(3):
        path = ROOT/f'{stage}-{slot}.npz'
        d = job.native.checked(path,files)
        cpu += _read(path.with_suffix('.json'))['cpu']
        if not slot:
            launches,panels = d['launch'],d['panel']
        np.testing.assert_array_equal(d['launch'],launches)
        np.testing.assert_array_equal(d['panel'],panels)
        np.testing.assert_array_equal(d['poses'],source.schedule(launches,stage=='practice'))
        for rgb,masks in zip(d['samples'],d['masks'][:2],strict=True):
            np.testing.assert_array_equal(np.packbits([camera.red(rgb),jaw.previous.mask(rgb)],axis=-1),masks)
        images.append([visual.features(*np.unpackbits(mask,axis=-1)) for mask in d['masks']])
    return np.log(np.stack(images,axis=1)),launches,panels,cpu


def load(files):
    files.update(Path(m.__file__) for m in (source,visual,job,visual.compare.blade_shape,learner,tool,
                source.examples,jaw,jaw.ray,jaw.previous,camera))
    episodes,train,_ = source.examples.load(files)
    y = np.stack([r['award'][:,0] for r in episodes],axis=1)
    forecasts = episodes[0]['forecast']
    for d in episodes:
        np.testing.assert_array_equal(forecasts,d['forecast'])
        assert d['valid'].all()
    x,old,_,a = frames('practice',files)
    z,new,panels,b = frames('test',files)
    np.testing.assert_array_equal(old,episodes[0]['launch'])
    assert not set(new)&(set(old)|set(train['launch']))
    assert len(new)==len(set(new))==40 and len(old)==52
    return tool.Practice(train['forecast'],train['award']),x,y,forecasts,z,new,panels,a+b


def fit(practice,x,y,f,role,n):
    brain = learner.Memory(practice,role)
    dim = visual.CUES.index(role) if role in visual.CUES else 3
    keys = x[:n,:,dim].reshape(-1)
    if role=='shuffle':
        keys = np.random.default_rng(281).permutation(keys)
    for value,forecast,side in zip(keys,np.repeat(f[:n],3,axis=0),y[:n].ravel(),strict=True):
        brain.write(value,forecast,0,int(side))
    return brain,dim


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    practice,x,y,f,z,new,panels,cpu = load(files)
    rows = []
    for n in STAGES:
        scores = {}
        for role in ROLES:
            brain,dim = fit(practice,x,y,f,role,n)
            predicted = np.array([[np.argmax(brain.read(h)) for h in row] for row in z[:,:,dim]])
            correct = predicted==np.arange(3)
            scores[role] = dict(correct=int(correct.sum()),by_sign=correct.sum(0).tolist(),
                              by_panel=[int(correct[panels==p].sum()) for p in range(3)],
                              missing=int((~np.isfinite(z[:,:,dim])).sum()),
                              confusion=[np.bincount(predicted[:,i],minlength=3).tolist() for i in range(3)],
                              predicted=predicted.tolist())
        rows.append(scores)
    full = rows[-1]
    v = full['relative']
    passed = (min(np.array(v['by_sign'])/len(new))>.70
              and min(np.array(v['by_panel'])/(3*np.bincount(panels)))>.70
              and v['correct']>max(full[k]['correct'] for k in ('horizontal','none','global','shuffle')))
    return dict(passed=bool(passed),counts=np.bincount(panels).tolist(),launch=new.tolist(),rows=rows,
              missing_practice=(~np.isfinite(x)).sum((0,1)).tolist(),capture=cpu,cpu=process_time()-start,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['passed'],d['capture'],d['cpu'],d['missing_practice'])
    for role,r in d['rows'][-1].items():
        print(role,[v[role]['correct'] for v in d['rows']],r['by_panel'],r['by_sign'],r['missing'],r['confusion'])
