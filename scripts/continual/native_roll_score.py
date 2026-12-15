"""CL190. Replay generated commands, identify stable native movements by arrival."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import native_roll as job
from .native_roll import ROOT,ROLES,LEAD,window,inverse,trial,digest,_read,_write


def report():
    meta = ROOT/'checks.json'
    log = _read(meta)
    assert all(digest(k)==v for k,v in log['pins'].items())
    files = {meta,ROOT/'responses.npz',Path(__file__),Path(job.__file__)}
    with np.load(ROOT/'responses.npz') as f:
        z = dict(f)
    d,b,_,_,_ = trial.archives()
    cuts = trial.cuts(d,files)
    plan = _read(inverse.ROOT/'results.json')
    rows = job.eligible(plan)
    np.testing.assert_array_equal(rows,z['index'][z['role']==-1])
    test,win = z['tested'],z['survived']
    assert test[:,4].all() and not win[~test].any()
    assert (test[:,[0,8]]==win[:,4,None]).all()
    assert (test[:,[1,2,3,5,6,7]]==win[:,[0,8]].all(1)[:,None]).all()
    cases = {}
    for i in rows:
        m = z['index']==i
        ref, = np.flatnonzero(m&(z['role']==-1))
        np.testing.assert_array_equal(z['u'][ref],b['u'][i,0])
        np.testing.assert_array_equal(z['approach'][ref],b['approach'][i,0])
        assert not win[ref].any()
        case = dict(counts=z['counts'][ref].tolist(),launch=int(d['launch'][i]))
        for j,role in enumerate(ROLES):
            ids = np.flatnonzero(m&(z['role']==j))
            assert len(set(z['id'][ids]))==len(ids)<=12
            q = z['target'][ids]
            cells = [(v[7]>=0.,*np.floor((v[8:10]-z['limits'][1,1:3])/.18)) for v in q]
            assert len(set(cells))==len(cells)
            with patch.object(window,'LEAD',LEAD):
                for late in (0,1):
                    take = ids[z['late'][ids]==late]
                    if len(take):
                        tape = window.movement(cuts[i]['ref'],z['limits'],z['u'][ref,:LEAD],z['target'][take],
                                               z['rate'][take],0 if late else int(b['lead'][i]))
                        np.testing.assert_array_equal(tape,z['u'][take])
            success = win[ids]
            a = z['approach'][ids]
            hit = a[:,18]==1
            n = a[:,7:10]*np.sign(a[:,8:9])
            speed = np.sum(z['pre'][ids,6:9]*n,axis=1)
            case[role] = dict(n=len(ids),late=int(z['late'][ids].sum()),rim=int((q[:,18]>.065).sum()),
                         hit=int(hit.sum()),positive=int(((speed>0)&hit).sum()),
                         forward=int(((z['exit'][ids,3]>0)&hit).sum()),
                         nominal=np.flatnonzero(success[:,4]).tolist(),
                         endpoints=np.flatnonzero(success[:,[0,4,8]].all(1)).tolist(),
                         stable=np.flatnonzero(success.all(1)).tolist())
        cases[str(i)] = case
    hard = [int(i) for i,v in plan['cases'].items() if v['group']=='hard']
    summary = {}
    for role in ROLES:
        g = {i:cases[str(i)][role] for i in hard if i in rows}
        counts = {k:sum(r[k] for r in g.values()) for k in ('n','hit','positive','forward','late','rim')}
        summary[role] = dict(**counts,first=[i for i,r in g.items() if 0 in r['stable']],
               four=[i for i,r in g.items() if any(t<4 for t in r['stable'])],
               **{k:[i for i,r in g.items() if r[k]] for k in ('nominal','endpoints','stable')})
    stable = sorted(set(i for r in summary.values() for i in r['stable']))
    return dict(cases=cases,hard=hard,summary=summary,stable=stable,passed=len(stable)>=2,cpu=log['cpu'],
                calls=int(test.sum()),pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['summary'],r['cpu'],r['calls'],r['cases']['17'])
