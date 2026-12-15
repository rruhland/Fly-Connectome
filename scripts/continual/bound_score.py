"""CL270. Compare gains against clipping and original commands."""
from pathlib import Path
import numpy as np
from . import bound_trials as job
from .bound_trials import ROOT,ctrl,digest,_read,_write


def summarize(d):
    won = d['award'][:,:,0]
    stable = d['award'].all(2)
    hit = d['approach'][:,:,18]==1
    active = d['active']
    assert np.all(~won|hit)
    if (~active).any():
        assert (d['unique'][~active]==1).all()
    result = {}
    for j,role in enumerate(ctrl.ROLES):
        result[role] = dict(contacts=int(hit[:,j].sum()),legal=int(won[:,j].sum()),
                stable=int(stable[:,j].sum()),touch_miss=int((~hit[:,0]&hit[:,j]).sum()),
                legal_miss=int((~hit[:,0]&won[:,j]).sum()),stable_miss=int((~hit[:,0]&stable[:,j]).sum()),
                saved=int((~won[:,0]&won[:,j]).sum()),lost=int((won[:,0]&~won[:,j]).sum()),
                new_stable=int((~stable[:,0]&stable[:,j]).sum()),old_stable_lost=int((stable[:,0]&~stable[:,j]).sum()),
                changed=int(np.any(d['commands'][:,j]!=d['commands'][:,0],axis=(1,2)).sum()))
    return dict(n=len(active),active=int(active.sum()),miss_active=int((active&~hit[:,0]).sum()),
                unique=int(d['unique'].sum()),scores=result)


def report():
    files = {Path(__file__),Path(job.__file__),Path(ctrl.__file__)}
    cpu = 0.
    data = []
    for j in (0,1):
        path = ROOT/f'trial-{j}.json'
        files.update([path,path.with_suffix('.npz')])
        d = _read(path)
        assert tuple(d['roles'])==ctrl.ROLES and all(digest(k)==v for k,v in d['pins'].items())
        with np.load(path.with_suffix('.npz')) as f:
            data.append(dict(f))
        cpu += d['cpu']
    panels = list(map(summarize,data))
    pooled = summarize({k:np.concatenate([p[k] for p in data]) for k in data[0]})
    a = pooled['scores']['redistribute']
    advance = (a['stable_miss']>=2 and a['stable']>=pooled['scores']['original']['stable'] and
               all(p['scores']['redistribute']['legal']>p['scores']['original']['legal'] for p in panels))
    return dict(panels=panels,pooled=pooled,advance=advance,cpu=cpu,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['cpu'])
    for p in [*r['panels'],r['pooled']]:
        print(p['active'],p['miss_active'],p['unique'])
        for k,v in p['scores'].items():
            print(k,*v.values())
