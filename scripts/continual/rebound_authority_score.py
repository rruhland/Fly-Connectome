"""CL515. Count cases with an alternative at each delay, including prior wins."""
import sys
from pathlib import Path
import numpy as np
from . import rebound_authority as job
from .rebound_authority import cuts,digest,worker,ROOT,COUNT


def stats(y,stable,contact):
    base = y[:,0]
    summary = []
    for i in range(y.shape[1]):
        win = y[:,i]
        summary.append(dict(legal=int(win.sum()),saved=int((win&~base).sum()),lost=int((~win&base).sum()),
            stable=int(stable[:,i].sum()),reliable=int((stable[:,i]&~base).sum())))
    access = y.any(1)&~base
    reliable = stable.any(1)&~base
    return dict(roles=summary,saves=int(access.sum()),stable=int(reliable.sum()),
                missed=int((access&~contact).sum()),best=max(s['saved'] for s in summary),
                best_net=max(s['saved']-s['lost'] for s in summary))


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(job.__file__)}
    train = worker.training(files)
    rows = []
    cpu = branches = 0
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        src = worker._read(path)
        assert all(digest(k)==v for k,v in src['pins'].items())
        cpu += src['cpu']
        for case,row in zip(cuts.cases(slot,files),src['rows'],strict=True):
            s,p,t,j,r,_ = case
            assert (p['card']['id'],j)==(row['id'],row['leg'])
            out = row['outcomes']
            job.engine.check(p,j,out[0])
            u,cue = job.propose(train,p,t,r)
            np.testing.assert_array_equal(row['u'],u)
            branches += row['branches']
            details = {}
            if cue is None:
                assert len(out)==1
                out = out*(1+2*COUNT)
            else:
                k,f = cue
                for i,d in enumerate((0,job.DELAY)):
                    assert np.all(u[1+i*COUNT:1+(i+1)*COUNT,:k+d]==u[0,:k+d])
                now = p['placements']['delivered'][j]
                details.update(trigger=k,forecast=f.tolist(),expected=r['clock']-k,
                    after=60*now['near_bounce']['time']-t,
                    arrived=None if not out[0]['hit'] else 60*now['near_contact']['time']-t-k)
                details['premature'] = bool(details['after']>k+1.e-8)
                if details['arrived'] is not None:
                    assert details['arrived']>0
                if 'later' in r['revision']:
                    end = np.array(r['revision']['later'])
                    details.update(errors=[np.abs(end[:3]-z[:3]).tolist() for z in (r['choice']['f'],f)])
            rows.append(dict(id=row['id'],leg=j,game=int(s['index'][0]),contact=out[0]['hit'],
                legal=[bool(v['side']) for v in out],stable=[v['stable'] for v in out],**details))
    assert len(rows)==93
    y,s = (np.array([r[k] for r in rows]) for k in ('legal','stable'))
    assert y[:,0].sum()==69 and s[:,0].sum()==64
    h = np.array([r['contact'] for r in rows])
    reports = []
    for i in (0,1):
        idx = np.r_[0,1+i*COUNT+np.arange(COUNT)]
        reports.append(stats(y[:,idx],s[:,idx],h))
    a = reports[0]
    passed = a['saves']>=8 and a['stable']>=4 and a['saves']-a['best']>=4
    leads = np.array([r['arrived'] for r in rows if r.get('arrived') is not None])
    errors = np.array([r['errors'] for r in rows if 'errors' in r])
    result = dict(rows=rows,delays=reports,advance=passed,branches=branches,cpu=cpu,
        seen=sum('trigger' in r for r in rows),n_contact=len(leads),contact_ticks=np.percentile(leads,[0,50,100]).tolist(),
        n_measure=len(errors),median_error=np.median(errors,axis=0).tolist(),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    worker._write(ROOT/'results.json',result)
    print({k:v for k,v in result.items() if k not in ('rows','delays','pins')})
    for d in reports:
        print({k:v for k,v in d.items() if k!='roles'},d['roles'][:3])


if __name__=='__main__':
    report()
