"""CL234. Informed lead and measured feedback availability on identical incoming cuts."""
from pathlib import Path
from time import process_time
import numpy as np
from . import drive_switch as job
from .drive_switch import ROOT,digest,_write,_read,native,history


def load(files):
    start = process_time()
    z,_ = history.load(files)
    pieces = []
    cpu = 0.
    for k in range(4):
        path = ROOT/f'trial-{k}.npz'
        d = native.checked(path,files)
        cpu += _read(path.with_suffix('.json'))['cpu']
        lim = d.pop('limits')
        if pieces:
            np.testing.assert_array_equal(lim,limits)
        limits = lim
        pieces.append(d)
    order = np.argsort(np.concatenate([p['index'] for p in pieces]))
    data = {k:np.concatenate([p[k] for p in pieces])[order] for k in pieces[0]}
    np.testing.assert_array_equal(data['index'],np.arange(62))
    np.testing.assert_array_equal(data['approach'][:,0,0],z['approach'][:,0])
    np.testing.assert_array_equal(data['outcome'][:,0,0,0],z['outcome'][:,0,0])
    np.testing.assert_array_equal(data['outcome'][:,0,0].all(1),z['outcome'][:,0].all(1))
    for i,n in enumerate(z['lead']+32):
        u = job.commands(z['commands'][i,0,:n],data['ref'][i],limits)
        np.testing.assert_array_equal(u,data['u'][i,:,:n])
    return data,z,limits,cpu+process_time()-start


def diff(a,b,launch):
    return dict(total=int(a.sum()),saved=np.flatnonzero(a&~b).tolist(),lost=np.flatnonzero(~a&b).tolist(),
                new_launches=np.unique(launch[a&~b]).tolist(),net=int(a.sum()-b.sum()))


def score(d,z,g,b):
    ix = z['index'][:,0]//16==g
    x = d['outcome'][:,b]&ix[:,None,None]
    y,v = x[...,0],x.all(2)
    hit = (d['approach'][:,b,:,18]==1)&ix[:,None]
    e = d['q'][ix,b,0,:7]-d['q'][ix,0,0,:7]
    gap = np.median(np.sqrt(np.mean(e**2,axis=2)),axis=0)
    return dict(n=int(ix.sum()),separation=gap.tolist(),hits=hit.sum(0).tolist(),
        legal=[diff(a,y[:,0],z['launch']) for a in y.T],
        stable=[diff(a,v[:,0],z['launch']) for a in v.T])


def report():
    files = {ROOT/'PROTOCOL.md',Path(__file__)}
    files.update(Path(o.__file__) for o in (native,job,history,history.trial))
    d,z,_,cpu = load(files)
    panels = [[score(d,z,g,b) for b in range(4)] for g in range(2)]
    allowed = []
    for b in range(1,4):
        if (all(p[b]['legal'][b]['net']>=2 and p[b]['separation'][5]>=.003 for p in panels)
             and sum(p[b]['stable'][b]['net'] for p in panels)>=0):
            allowed.append(b)
    y = d['outcome'][...,0]
    return dict(panels=panels,advance=allowed,branches=int(y.size+2*y.sum()),cpu=cpu,
                launch=z['launch'].tolist(),index=z['index'].tolist(),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['branches'],r['cpu'])
    for p in r['panels']:
        for b,s in enumerate(p):
            print(b,round(s['separation'][5],4),s['hits'],*[list(a['total'] for a in s[k]) for k in ('legal','stable')])
