"""CL366. Score local experimental inverses separately from attainable outcomes."""
from pathlib import Path
import numpy as np
from . import departure_inverse as job
from .departure_inverse import ROOT,ROLES,_read,_write,digest


def summary(rows):
    def stats(index):
        out = [(r['outcomes'][0],r['outcomes'][index]) for r in rows]
        paid = sum(bool(v['side']) for _,v in out)
        s = dict(hit=sum(v['hit'] for _,v in out),legal=paid,stable=sum(v['stable'] for _,v in out),
                 target=sum(v['side']==r['sign'] for r,(_,v) in zip(rows,out,strict=True)),
                 saved=sum(bool(v['side']) and not b['side'] for b,v in out),
                 lost=sum(bool(b['side']) and not v['side'] for b,v in out),
                 stable_save=sum(v['stable'] and not b['side'] for b,v in out),
                 short_save=sum(r['short'] and v['stable'] for r,(_,v) in zip(rows,out,strict=True)))
        if index>=21:
            trials = [(np.subtract(v['exit'],b['exit']),r['options'][index-21])
                       for r,(b,v) in zip(rows,out,strict=True) if b['hit'] and v['hit']]
            delta = np.array([k for k,_ in trials])
            want,pred = [np.array([z[k] for _,z in trials]) for k in ('want','pred')]
            s.update(aligned=int(np.sum((want*delta).sum(1)>0)),
                     closer=int(np.sum(np.linalg.norm(want-delta,axis=1)<np.linalg.norm(want,axis=1))),
                     error=float(np.median(np.linalg.norm(delta-pred,axis=1))),
                     prediction=float(np.median(np.linalg.norm(pred,axis=1))))
        return s
    def available(group,indices):
        failed = [r for r in group if not r['outcomes'][0]['side']]
        rescued = [r for r in failed if any(r['outcomes'][k]['stable'] for k in indices)]
        return dict(stable=len(rescued),short=sum(r['short'] for r in rescued),
                    launches=len({r['id'] for r in rescued}))
    scores = {key:stats(j) for j,key in enumerate(ROLES)}
    best = max(ROLES[1:21],key=lambda k:(scores[k]['legal'],scores[k]['stable']))
    return dict(n=len(rows),scores=scores,best=best,
                probes=available(rows,range(1,21)),union=available(rows,range(1,23)))


def report():
    files = {Path(__file__)}
    cpu = 0.
    rows = []
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        for r,b in zip(d['rows'],_read(job.old.ROOT/path.name)['rows'],strict=True):
            assert r['panel']==slot//2 and len(r['outcomes'])==23
            assert (r['id'],r['leg'],r['outcomes'][0])==(b['id'],b['leg'],b['outcomes'][0])
            if r['outcomes'][0]['hit']:
                options = job.inverse(r['outcomes'][:21],r['sign'])
                for a,c in zip(options,r['options'],strict=True):
                    for key in a:
                        np.testing.assert_allclose(a[key],c[key],atol=1.e-10,rtol=0.)
            else:
                assert not r['options'] and all(v==r['outcomes'][0] for v in r['outcomes'])
            rows.append(r)
    assert len(rows)==70 and sum(r['short'] for r in rows)==20
    panels = [summary([r for r in rows if r['panel']==i]) for i in (0,1)]
    assert not set(r['id'] for r in rows if r['panel']==0)&set(r['id'] for r in rows if r['panel']==1)
    fixed = [p['scores'][panels[1-i]['best']] for i,p in enumerate(panels)]
    passing = [k for k in ROLES[-2:] if all(p['scores'][k][key]>p['scores']['base'][key]
               for p in panels for key in ('legal','stable')) and
               sum(p['scores'][k]['legal'] for p in panels)>sum(v['legal'] for v in fixed)]
    capacity = all(p['union']['stable']>=2 for p in panels) and sum(p['union']['short'] for p in panels)>=6
    return dict(cpu=cpu,branches=sum(r['branches'] for r in rows),panels=panels,fixed=fixed,passing=passing,
                capacity=capacity,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['branches'],d['passing'],d['capacity'])
    for p,f in zip(d['panels'],d['fixed']):
        print(p['n'],p['union'],p['probes'],p['best'],'held fixed',f)
        for k in ['base','point','corridor']:
            print(k,p['scores'][k])
