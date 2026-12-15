"""CL257. Distinguish single-shot feedback, cross-launch memory and hindsight."""
from pathlib import Path
import numpy as np
from . import midflight_trials as job
from .midflight_trials import ROOT,ROLES,_read,_write,digest


def summarize(rows):
    y = np.array([r['award'] for r in rows])
    hits = np.array([r['hit'] for r in rows])
    assert (hits|~y[:,:,0]).all()
    ids = np.array([r['launch'] for r in rows])
    kept = [r for r in rows if r['decision'] is not None]
    err = np.array([r['errors'] for r in kept])
    lead = [r['contact_ticks']-r['decision'] for r in kept if r['contact_ticks'] is not None]
    active = 0
    for i,r in enumerate(rows):
        if r['leg']==1:
            assert r['prior'][1]==0
        assert r['prior'][0]==sum(r['prior'][2:])==active
        if r['decision'] is not None:
            assert r['decision']<r['label']
            active += 1
        else:
            assert np.all(y[i,:,0]==y[i,0,0])
    def stats(i):
        baseline,actual = y[:,0,0].astype(int),y[:,i,0].astype(int)
        delta = actual-baseline
        best = max([0]+[int(delta[ids==j].sum()) for j in set(ids)])
        return dict(legal=int(actual.sum()),stable=int(y[:,i].all(1).sum()),touch=int(hits[:,i].sum()),
            rescued=int((delta>0).sum()),displaced=int((delta<0).sum()),margin=int(delta.sum())-best,
            median_mm=round(1000*float(np.median(np.linalg.norm(err[:,i,:2],axis=1))),2),
            median_ms=round(1000*float(np.median(abs(err[:,i,2]))),2),
            first=int(actual[:5].sum()))
    scores = {k:stats(i) for i,k in enumerate(ROLES)}
    a,b,c = (scores[k] for k in ROLES[:3])
    advance = b['legal']>max(a['legal'],c['legal']) and b['stable']>=a['stable']
    carry = scores['online']['legal']>max(b['legal'],scores['reset']['legal'])
    return dict(n=len(rows),revised=active,prior=kept[-1]['prior'],launches=len(set(ids)),
                contact_lead_ms=(np.percentile(lead,[0,50,100])*1000/60).round(2).tolist(),
                scores=scores,advance=advance,carry=carry,branches=int(11*len(rows)+2*y[:,1:,0].sum()))


def report():
    files = {Path(job.__file__),Path(__file__)}
    cpu = 0.
    panels = []
    for prefix,n in [('cuts',4),('panel',2)]:
        for i in range(n):
            f = ROOT/f'{prefix}-{i}.json'
            files.add(f)
            d = _read(f)
            assert all(digest(p)==h for p,h in d['pins'].items())
            cpu += d['cpu']
            if prefix=='panel':
                assert tuple(d['roles'])==ROLES
                panels.append(summarize(d['rows']))
    assert [d['scores']['stock']['legal'] for d in panels]==[40,17]
    return dict(panels=panels,advance=all(p['advance'] for p in panels),carry=all(p['carry'] for p in panels),
                cpu=cpu,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    data = report()
    _write(ROOT/'results.json',data)
    for p in data['panels']:
        print({k:v for k,v in p.items() if k!='scores'})
        for k,v in p['scores'].items():
            print(k,*v.values())
    print(data['advance'],data['carry'],data['cpu'])
