"""CL262. Matched single-arrival evidence. No game-length inference."""
from pathlib import Path
import numpy as np
from . import surface_controls as job
from .surface_controls import ROOT,ROLES,digest,_read,_write


def panel(rows):
    y = np.array([r['award'] for r in rows])
    hit = np.array([r['hit'] for r in rows])
    choice = np.array([r['choice'] for r in rows])
    src = np.array([r['source'] for r in rows])
    active = np.array([r['active'] for r in rows])
    err = np.array([r['error'] for r in rows if r['error'] is not None])
    assert np.all(hit|~y[:,:,0])
    assert np.array_equal(src[:,-2],src[:,-1])
    def summary(i):
        paid = y[:,i,0]
        delta = y[:,0,0].astype(int)-paid
        dv = np.linalg.norm(err[:,i,:3]*[1.,1.,4.],axis=1)
        return dict(legal=int(paid.sum()),stable=int(y[:,i].all(1).sum()),touch=int(hit[:,i].sum()),
              first=int(paid[0]),five=int(paid[:5].sum()),after_four=int(paid[4:].sum()),
              active=int(active[:,i].sum()),different=int((choice[:,i]!=choice[:,0]).sum()),
              rescued_online=int((delta>0).sum()),lost_online=int((delta<0).sum()),
              time_ms=round(float(np.median(abs(err[:,i,2]))*1000),2),
              distance_mm=round(float(np.median(dv)*1000),2))
    scores = {k:summary(j) for j,k in enumerate(ROLES)}
    a,b,c = (scores[k] for k in ROLES[:3])
    passed = a['legal']>max(b['legal'],c['legal']) and a['stable']>=b['stable']
    return dict(n=len(rows),writes=len(err),wins=sum(r['error'] is not None and r['award'][0][0] for r in rows),
          scores=scores,passed=passed,feedback=a['legal']>max(scores[k]['legal'] for k in ('wins','faults')))


def report():
    from scripts.experimental import tt1065_rotary_transfer as bodymap
    files = {Path(job.__file__),Path(__file__),bodymap.MODEL}
    cpu = 0.
    results,rows = [],[]
    for p in range(2):
        for prefix in ('live','panel'):
            path = ROOT/f'{prefix}-{p}.json'
            files.add(path)
            d = _read(path)
            assert all(digest(f)==h for f,h in d['pins'].items())
            cpu += d['cpu']
            if prefix=='live':
                history = d['rows']
        assert tuple(d['roles'])==ROLES
        arm,player,memory = bodymap.Arm(),job.motor.Motor(False),job.Histories()
        for r,s in zip(history,d['rows'],strict=True):
            decisions,label = job.verify(player,arm,memory,r)
            assert r['launch']==s['launch'] and s['hit'][0]==r['hit'] and s['award'][0][0]==r['won']
            tapes = np.stack([v[0] for v in decisions.values()])
            ids = np.unique(tapes,axis=0,return_inverse=True)[1].ravel()
            np.testing.assert_array_equal(ids,s['choice'])
            if label is not None:
                np.testing.assert_array_equal(np.array([v[2] for v in decisions.values()])-label[1],s['error'])
        results.append(panel(d['rows']))
        rows.extend(d['rows'])
    assert len(rows)==len(set(r['launch'] for r in rows))==28
    scores = [x['scores'] for x in results]
    total = {k:sum(s[k]['legal'] for s in scores) for k in ROLES}
    margin = total['online']-max(total['reset'],total['always'])-1
    advance = all(d['passed'] for d in results) and margin>0 and total['online']>max(total[k] for k in ('last','average'))
    return dict(panels=results,total=total,advance=advance,feedback=all(d['feedback'] for d in results),
           margin=margin,cpu=cpu,branches=sum(r['branches'] for r in rows),
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k not in ('panels','pins')})
    for p in d['panels']:
        print(p['n'],p['writes'],p['wins'])
        for k,v in p['scores'].items():
            print(k,*v.values())
