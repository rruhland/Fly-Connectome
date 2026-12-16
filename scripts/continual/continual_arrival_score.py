"""CL310. Reissue all decisions and count saved and displaced target hits."""
from pathlib import Path
import numpy as np
from . import continual_arrival_trials as job
from .continual_arrival_trials import ROOT,actor,motor,base,digest,_read,_write


def summary(rows):
    signs = np.array([r['sign'] for r in rows])
    y = np.array([r['sides'] for r in rows])
    good = y==signs[:,None]
    legal = y!=0
    p = np.array([r['panel'] for r in rows])
    n = np.array([r['n'] for r in rows])
    def diff(mask,i):
        return [int(np.sum(mask[:,a]&~mask[:,b])) for a,b in [(0,i),(i,0)]]
    return {k:dict(target=int(good[:,i].sum()),legal=int(legal[:,i].sum()),
                 stable=sum(r['stable'][i] for r in rows),contacts=sum(r['hit'][i] for r in rows),
                 panels=[int(good[p==j,i].sum()) for j in range(3)],
                 curve=[int(good[b,i].sum()) for b in (n==0,n==1,(n>1)&(n<5),n>=5)],
                 target_diff=diff(good,i),legal_diff=diff(legal,i))
             for i,k in enumerate(actor.ROLES)}


def criterion(normal,muted):
    m,r = muted['carry'],muted['reset']
    pooled = {k:v['target']+normal[k]['target'] for k,v in muted.items()}
    return (m['target']>=r['target']+10 and all(a>b for a,b in zip(m['panels'],r['panels'],strict=True))
            and normal['carry']['target']>=normal['reset']['target']-4
            and pooled['carry']>max(pooled['mean'],pooled['middle']))


def report():
    from scripts.experimental import tt1065_rotary_transfer as kine
    arm,player = kine.Arm(),motor.Motor(False)
    files = {Path(__file__),Path(job.__file__)}
    inputs = [(p,r,t) for p,s,r,_,t in base.source.inputs(files)]
    assert len(inputs)==len({r['launch'] for _,r,_ in inputs})==40
    rows = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        mode,sign = d['mode'],d['sign']
        assert (mode,sign)==(('regular','muted')[slot//2],(-1,1)[slot%2])
        for p in range(3):
            streams = [actor.Stream(k) for k in actor.ROLES]
            archive = [(r,t) for panel,r,t in inputs if panel==p]
            group = [r for r in d['rows'] if r['panel']==p]
            assert len(group)==(15,13,12)[p]
            for n,(r,(w,t)) in enumerate(zip(group,archive,strict=True)):
                assert r['h']==w['h'] and r['launch']==w['launch']
                u,f,x = actor.decisions(player,arm,r['h'],streams,sign)
                np.testing.assert_array_equal(u,np.asarray(r['u'])[r['index']])
                tick,label = motor.cam.measurement(t[mode])
                assert tick==r['tick'] and (r['margin'] is None or r['margin']>0)
                np.testing.assert_array_equal(label,r['label'])
                actor.write(streams,r['sides'],f,x,label)
                rows.append(dict(r,sign=sign,mode=mode,n=n))
    normal,muted = [summary([r for r in rows if r['mode']==mode]) for mode in ('regular','muted')]
    return dict(normal=normal,muted=muted,passed=criterion(normal,muted),cpu=cpu,
        branches=sum(r['branches'] for r in rows),write_max_us=max(r['ns'] for r in rows)/1000,
        margin=min(r['margin'] for r in rows if r['margin'] is not None),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'],r['branches'],r['margin'],r['write_max_us'])
    for mode in ('normal','muted'):
        print(mode)
        for k,v in r[mode].items():
            print(k,*v.values())
