"""CL240. Separate demonstration generation on known and disjoint launches."""
from pathlib import Path
from time import process_time
import numpy as np
from . import optical_practice as job
from .optical_practice import ROOT,NAMES,prior,history,native,digest,_read,_write


def load(files):
    b,m,r,_ = prior.load(files)
    parts = []
    cpu = 0.
    for k in range(4):
        path = ROOT/f'trial-{k}.npz'
        parts.append(native.checked(path,files))
        cpu += _read(path.with_suffix('.json'))['cpu']
    ix = np.argsort(np.concatenate([p['index'] for p in parts]))
    d = {k:np.concatenate([p[k] for p in parts])[ix] for k in parts[0]}
    np.testing.assert_array_equal(d['index'],np.arange(155))
    np.testing.assert_array_equal(d['forecast'],job.forecasts(files,b,m,r))
    valid = np.isfinite(d['target'][...,0])
    assert not d['outcome'][~valid].any()
    for h,cap in enumerate((np.deg2rad(60)/.192,np.deg2rad(60)/.192,3.)):
        rows = d['target'][:,h]
        speed = np.max(abs(rows[...,7:12]-b['at_cue'][:,None,:5]),axis=2)/rows[...,0]
        assert np.nanmax(speed)<cap+1.e-9
    return b,m,r,d,cpu


def count(y,valid,known):
    ok,stable = y[...,0],y.all(2)
    row = dict(n=len(y),actions=int(valid.sum()),legal=int(ok.sum()),first=int(ok[:,0].sum()),
               first_stable=int(stable[:,0].sum()),any=int(ok.any(1).sum()),stable=int(stable.any(1).sum()))
    if known is not None:
        for name,a,c in [('first',ok[:,0],known[:,0,0]),('legal',ok.any(1),known[...,0].any(1)),
                         ('stable',stable.any(1),known.all(2).any(1))]:
            row[name+'_saves'] = np.flatnonzero(a&~c).tolist()
            row[name+'_losses'] = np.flatnonzero(c&~a).tolist()
        row['new'] = np.flatnonzero(stable.any(1)&~known[...,0].any(1)).tolist()
    return row


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',job.motor.BANK}
    files.update(Path(o.__file__) for o in (job,prior,prior.archive,history,native,job.motor,job.motor.cam,native.practice))
    b,m,r,d,cpu = load(files)
    rows = []
    for ix in [np.arange(103),*[(103+np.flatnonzero(b['group'][103:]==g)) for g in range(2)]]:
        known = None if ix[0]<103 else r['outcome'][ix-103,5:9]
        block = {name:count(d['outcome'][ix,h],np.isfinite(d['target'][ix,h,:,0]),known)
                 for h,name in enumerate(NAMES)}
        if known is not None:
            block['original'] = count(known,np.ones(known.shape[:2],bool),None)
        rows.append(block)
    train,panels = rows[0],rows[1:]
    total = lambda name,k:sum(p[name][k] for p in panels)
    beats = (all(p['loaded']['first']>p['wide']['first'] for p in panels)
            and total('loaded','first_stable')>=total('wide','first_stable') and total('loaded','first')>=.6*52)
    choices = [k for k in NAMES if train[k]['first']>=.60*103 and
               all(p[k]['first']>=.5*p[k]['n'] for p in panels)]
    chosen = max(choices,key=lambda k:train[k]['first'],default=None)
    return dict(train=train,panels=panels,travel=beats,chosen=chosen,cpu=cpu+process_time()-start,
          branches=int(d['branches'].sum()),pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['travel'],r['chosen'],r['cpu'],r['branches'])
    for p in [r['train'],*r['panels']]:
        for k,v in p.items():
            print(k,*[v[s] for s in ('n','actions','legal','first','first_stable','any','stable')],
                  {s:len(z) for s,z in v.items() if isinstance(z,list)})
