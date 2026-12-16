"""CL311. Audit public decisions, native contacts, factual histories and latency."""
from pathlib import Path
import numpy as np
from . import optical_servo_controls as job
from .optical_servo_controls import ROOT,ROLES,live,motor,digest,_read,_write


def summary(rows):
    sides = np.array([r['sides'] for r in rows])
    legal = sides!=0
    good = sides==np.array([r['sign'] for r in rows])[:,None]
    n = np.array([r['n'] for r in rows])
    panel = np.array([r['panel'] for r in rows])
    def paired(mask,i):
        return [int(np.sum(mask[:,a]&~mask[:,b])) for a,b in ((0,i),(i,0))]
    return {k:dict(target=int(good[:,i].sum()),legal=int(legal[:,i].sum()),
             stable=sum(r['stable'][i] for r in rows),hit=sum(r['hit'][i] for r in rows),
             groups=[int(good[panel==p,i].sum()) for p in range(2)],
             curve=[int(good[b,i].sum()) for b in (n==0,n==1,(n>1)&(n<5),n>=5)],
             target_diff=paired(good,i),legal_diff=paired(legal,i))
            for i,k in enumerate(ROLES)}


def criteria(groups):
    pooled = {k:sum(g[k]['target'] for g in groups) for k in ROLES}
    gain = all(g['online']['target']>=g['reset']['target']+5 and
          all(a>b for a,b in zip(g['online']['groups'],g['reset']['groups'],strict=True)) for g in groups)
    constant = pooled['online']>max(pooled[k] for k in ('reset','half','full','drive'))
    continued = all(g['online']['target']>max(g['first']['target'],g['last']['target']) for g in groups)
    return dict(vs_reset=gain,beats_constant=constant,continued=continued)


def latency(times):
    x = np.asarray(times)/1e6
    return dict(n=len(x),median=float(np.median(x)),p99=float(np.percentile(x,99)),
                maximum=float(x.max()),late=int(np.sum(x>1000/60)))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(job.__file__),Path(__file__)}
    arm = body.Arm()
    rows,times,cues,margin = [],[],[],[]
    cpu = 0.
    writes = [0,0]
    for slot in range(4):
        live_path,path = [ROOT/f'{name}-{slot}.json.gz' for name in ('live','case')]
        files.update((live_path,path))
        data,control = _read(live_path),_read(path)
        for bundle in (data,control):
            assert all(digest(p)==v for p,v in bundle['pins'].items())
            cpu += bundle['cpu']
        assert len(data['rows'])==[15,13][slot%2] and data['level']==live.LEVEL[slot//2]
        memory = job.Replay(arm)
        for i,(r,w) in enumerate(zip(data['rows'],control['rows'],strict=True)):
            assert r['launch']==w['launch'] and r['sign']==(-1,1)[(i+slot%2)%2]
            np.testing.assert_array_equal(memory.issue(r),np.asarray(w['unique'])[w['index']])
            assert bool(w['sides'][0])==r['won'] and w['hit'][0]==r['hit']
            label = motor.cam.measurement(r['track'])
            if label is not None:
                writes[int(r['won'])] += 1
                for e in r['events']:
                    if e['kind']=='contact' and e['side']==1:
                        margin.append(60*e['time']-r['cue']-label[0])
            rows.append(dict(w,panel=slot%2,sign=r['sign'],n=i,level=data['level']))
            times.extend(r['ns'])
            cues.append(r['cue_ns'])
    assert len({r['launch'] for r in rows})==28
    stats = [summary([r for r in rows if r['level']==v]) for v in live.LEVEL]
    return dict(stats=stats,criteria=criteria(stats),writes=writes,margin=min(margin),
         branches=sum(r['branches'] for r in rows),cpu=cpu,feedback=latency(np.array(times)[:,1]),
         cue=latency(cues),loop=latency(np.array(times)[:,0]),
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    for k,v in r.items():
        if k not in ('pins','stats'):
            print(k,v)
    for d in r['stats']:
        for k,v in d.items():
            print(k,*v.values())
