"""CL186. Check command generation, rank diversity and early-cut robustness."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import ranked_faces as job
from .ranked_faces import ROOT,ROLES,learned,digest,_read,_write,trial,LEAD,source,window


def report():
    meta = ROOT/'checks.json'
    log = _read(meta)
    assert all(digest(k)==v for k,v in log['pins'].items())
    files = {meta,ROOT/'responses.npz',Path(__file__),Path(job.__file__)}
    with np.load(ROOT/'responses.npz') as f:
        z = dict(f)
    d,b,_,_,_ = trial.archives()
    bank,ix = source.initial(d,b)
    cuts = trial.cuts(d,files)
    train = _read(learned.ROOT/'results.json')['training']['launches']
    rows = ix[~bank['outcome'][ix,:,0].any(1)&~np.isin(d['launch'][ix],train)]
    np.testing.assert_array_equal(rows,z['index'][z['role']==-1])
    test = z['tested']
    win = z['survived']
    assert test[:,4].all() and not win[~test].any()
    assert (test[:,[0,8]]==win[:,4,None]).all()
    assert (test[:,[1,2,3,5,6,7]]==win[:,[0,8]].all(1)[:,None]).all()
    cases = {}
    for i in rows:
        m = z['index']==i
        ref, = np.flatnonzero(m&(z['role']==-1))
        np.testing.assert_array_equal(z['u'][ref],b['u'][i,0])
        np.testing.assert_array_equal(z['approach'][ref],b['approach'][i,0])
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
            case[role] = dict(n=len(ids),late=int(z['late'][ids].sum()),negative=int(sum(q[:,7]<0)),
                         hit=int((z['approach'][ids,18]==1).sum()),
                         nominal=np.flatnonzero(success[:,4]).tolist(),
                         endpoints=np.flatnonzero(success[:,[0,4,8]].all(1)).tolist(),
                         stable=np.flatnonzero(success.all(1)).tolist())
        cases[str(i)] = case
    def summary(pool):
        group = [cases[str(i)] for i in pool]
        r = dict(n=len(pool),available=sum(sum(c['counts'][2:4]) for c in group),
                 feasible=sum(sum(c['counts'][4:]) for c in group))
        for k in ROLES:
            seq = [c[k] for c in group]
            r[k] = dict(trials=sum(c['n'] for c in seq),late=sum(c['late'] for c in seq),
                        first=sum(0 in c['stable'] for c in seq),four=sum(any(x<4 for x in c['stable']) for c in seq),
                        **{label:[int(i) for i,c in zip(pool,seq) if c[label]]
                           for label in ('hit','nominal','endpoints','stable')})
        return r
    main = summary(rows[rows!=17])
    scores = [len(main[k]['stable']) for k in ROLES]
    hard = learned.early.INDEX[:-1]
    return dict(cases=cases,main=main,hard=summary(hard),additional=summary(rows[~np.isin(rows,learned.early.INDEX)]),
                passed=scores[2]>=2 and scores[2]>max(scores[:2]),cpu=log['cpu'],calls=int(test.sum()),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['calls'],r['passed'])
    for k in ('main','hard','additional'):
        print(k,r[k])
    print(r['cases']['17'])
