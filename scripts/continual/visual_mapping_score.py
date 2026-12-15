"""CL194. Read matched public outcomes for action and no-write probes."""
from pathlib import Path
import numpy as np
from . import visual_trial as sim
from .visual_trial import ROOT,DATA,MODES,PANELS,old,_read,_write,digest


def reward(labels,slots,ids,goal,a):
    # Labels vary by arrival and grip. Index one command per practice schedule.
    y = labels[slots,ids,0,a]
    hit = y==goal
    stable = hit&(labels[slots,ids,1,a]==goal)&(labels[slots,ids,2,a]==goal)
    return np.stack([y!=0,hit,stable],axis=-1)


def outcomes(data,d,name,ids):
    launch = d['launch'][ids]
    starts = np.flatnonzero(np.diff(launch)!=0)+1
    rows = []
    for k,(block,g,slots,probes) in enumerate(sim.schedules(launch)):
        def actual(key):
            return reward(d['sides'],slots[:,None],ids[:,None],g[:,None],data[name+'_'+key][k])
        main,skip = actual('action'),actual('skip')
        rest = ids[block>0]
        test = reward(d['sides'],probes[:,None,None],rest[:,None],g[block==1][0],data[name+'_probe'][k])
        first = reward(d['sides'],probes[0],ids[starts[0]],g[block==1][0],data[name+'_first'][k])
        assert np.array_equal(main[1:],skip[1:])
        rows.append((main,skip,test,first))
    return [np.stack(v) for v in zip(*rows)],block,starts


def panel(data,d,name,ids):
    (main,skip,test,first),block,starts = outcomes(data,d,name,ids)
    def sums(y):
        return y.sum(1).mean((0,1)).tolist()
    out = {}
    none = MODES.index('none')
    for j,mode in enumerate(MODES):
        a = main[:,j]
        hit = a[...,1]
        baseline = main[:,none,...,1]
        out[mode] = dict(total=sums(a),first5=sums(a[:,:5]),
           blocks=[sums(a[:,block==k]) for k in range(3)],
           gained=float((hit&~baseline).sum(1).mean()),lost=float((baseline&~hit).sum(1).mean()),
           probes=[sums(test[:,j,k]) for k in range(4)],once=first[:,j].mean((0,1)).tolist())
    effects = {}
    for signal,won in [('win',True),('fault',False)]:
        sel = main[:,0,:,:,0][:,starts-1]==won
        a,b = main[:,0,starts],skip[:,0,starts]
        changed = data[name+'_action'][:,0,starts]!=data[name+'_skip'][:,0,starts]
        def mean(v):
            return (v&sel).sum(1).mean().item()
        def delta(i):
            return [mean(a[...,i]&~b[...,i]),mean(b[...,i]&~a[...,i])]
        effects[signal] = dict(n=mean(sel),changed=mean(changed),legal=delta(0),hit=delta(1))
    full = out['full']
    success = full['total'][1]
    gate = (all(success>out[k]['total'][1] for k in ('uniform','none','blind','random','reset'))
            and full['total'][0]>out['none']['total'][0]
            and full['probes'][0][1]>out['none']['probes'][0][1]
            and full['probes'][3][1]>=out['none']['probes'][3][1]-1)
    both = (all(success>out[k]['total'][1] for k in ('wins','faults'))
            and all(v['hit'][0]>0 for v in effects.values()))
    return dict(n=len(ids),blocks=np.bincount(block).tolist(),roles=out,effects=effects,passed=gate,both=both)


def report():
    path = ROOT/'checks.json'
    log = _read(path)
    assert all(digest(k)==v for k,v in log['pins'].items())
    d,_,files = old.src.load()
    files.update([DATA,path,Path(__file__),Path(sim.__file__)])
    with np.load(DATA) as f:
        data = dict(f)
    panels = {k:panel(data,d,k,ids) for k,ids in PANELS.items()}
    return dict(panels=panels,passed=all(v['passed'] for v in panels.values()),
           both=all(v['both'] for v in panels.values()),cpu=log['cpu'],init=log['init'],
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['both'],r['cpu'],r['init'])
    for name,g in r['panels'].items():
        print(name,g['passed'],g['both'],g['blocks'],g['effects'])
        for k,v in g['roles'].items():
            print(k,np.round([*v['total'],v['first5'][1],*[a[1] for a in v['blocks']],v['once'][1],
                             *[a[1] for a in v['probes']],v['gained'],v['lost']],2))
