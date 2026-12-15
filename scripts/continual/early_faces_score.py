"""CL184. Native returns and measurement of the loaded arm at scheduled contact."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import early_tracking as tracking, early_faces as run
from .early_faces import ROOT, INDEX, ROLES, LEAD, trial, window, _read, _write, digest


def group(d,trace,idx):
    a = d['approach'][idx]
    won = d['survived'][idx]
    tested = d['tested'][idx]
    assert np.all(tested[:,4])
    assert np.all(tested[:,[0,8]]==won[:,4,None])
    assert np.all(tested[:,[1,2,3,5,6,7]]==won[:,[0,8]].all(1)[:,None])
    target = d['target'][idx]
    t = LEAD+np.rint(target[:,0]*60).astype(int)
    z = trace[idx,t]
    ref = trace[idx,t-1,11:16]
    assert np.isfinite(z).all() and np.isfinite(ref).all()
    goal = target[:,7:12]
    q = z[:,6:11]
    median = lambda x:np.median(x,axis=0).tolist()
    return dict(n=len(a),calls=int(tested.sum()),contacts=int((a[:,18]==1).sum()),legal=int(won[:,4].sum()),
                endpoints=int(won[:,[0,4,8]].all(1).sum()),stable=int(won.all(1).sum()),
                first=bool(won[0].all()),valid_moving=int(np.isfinite(d['moving'][idx]).sum()),
                goal=median(goal),measured=median(q),reference=median(ref),abs_tracking=median(abs(ref-q)),
                abs_target=median(abs(goal-q)),abs_command=median(abs(goal-ref)),
                shoulder_negative=int((q[:,1]<0.).sum()),shoulder_positive_goal=int((goal[:,1]>0.).sum()),
                ball_error=median(np.linalg.norm(z[:,:3]-target[:,1:4],axis=1)))


def report():
    data,checks = tracking.load()
    m = _read(ROOT/'tracking.json')
    assert all(digest(f)==h for f,h in m['pins'].items())
    with np.load(ROOT/'tracking.npz') as f:
        tr = f['trace']
    d,b,_,_,files = trial.archives()
    memory = trial.cuts(d,files)
    assert set(data['index'])==set(INDEX)
    cases = {}
    with patch.object(window,'LEAD',LEAD):
        for i in INDEX:
            here = data['index']==i
            base, = np.flatnonzero(here&(data['role']==0))
            np.testing.assert_array_equal(data['approach'][base],b['approach'][i,0])
            np.testing.assert_array_equal(data['u'][base],b['u'][i,0])
            case = dict(launch=int(d['launch'][i]),counts=data['counts'][base].tolist())
            for j,name in enumerate(ROLES[1:],1):
                ix = np.flatnonzero(here&(data['role']==j))
                assert len(ix)==case['counts'][4]
                u = window.movement(memory[i]['ref'],data['limits'],data['u'][base,:LEAD],
                       data['target'][ix],data['rate'][ix],int(b['lead'][i]) if j%2 else 0)
                np.testing.assert_array_equal(u,data['u'][ix])
                if not j%2:
                    np.testing.assert_array_equal(data['target'][ix],data['target'][ix-len(ix)])
                case[name] = group(data,tr,ix)
            cases[str(i)] = case
    main = {}
    for j,name in enumerate(ROLES[1:],1):
        ix = np.flatnonzero((data['index']!=17)&(data['role']==j))
        main[name] = group(data,tr,ix)
        main[name]['wins'] = [i for i in INDEX[:-1] if cases[str(i)][name]['stable']]
    files = [ROOT/'checks.json',ROOT/'tracking.json',Path(__file__),Path(run.__file__),Path(tracking.__file__)]
    return dict(cases=cases,main=main,passed=any(len(main[k]['wins'])>=2 for k in ('static','moving')),
                cpu=m['cpu']+checks['cpu'],trials=int(data['tested'].sum()),replays=len(tr),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['trials'],r['replays'],r['passed'])
    for k,v in r['main'].items():
        print(k,v['n'],v['contacts'],v['shoulder_negative'],v['shoulder_positive_goal'],v['ball_error'])
        print(np.round([v[q] for q in ('goal','reference','measured','abs_target','abs_tracking','abs_command')],3))
