"""CL241. Verify the deployment bank and action traces before scoring."""
from pathlib import Path
from time import process_time,perf_counter_ns
import numpy as np
from . import pose_recall_trials as job
from .pose_recall_trials import ROOT,learner,prior,native,digest,_read,_write


def load(files):
    b,_,r,_ = prior.job.prior.load(files)
    bank = job.read(files)
    parts = []
    cpu = 0.
    for k in range(4):
        path = ROOT/f'trial-{k}.npz'
        parts.append(native.checked(path,files))
        cpu += _read(path.with_suffix('.json'))['cpu']
    order = np.argsort(np.concatenate([d['index'] for d in parts]))
    d = {k:np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
    np.testing.assert_array_equal(d['index'],r['index'])
    np.testing.assert_array_equal(d['outcome'][:,0],r['outcome'][:,5])
    np.testing.assert_array_equal(d['approach'][:,0],r['approach'][:,5])
    assert not set(b['launch'][bank['source']])&set(b['launch'][103:])
    timings = []
    for j,i in enumerate(d['index']):
        begin = 14-b['lead'][i]
        for h,role in enumerate(learner.ROLES):
            start = perf_counter_ns()
            u,k = learner.issue(bank,r['frozen'][j],b['at_cue'][i],role,46-begin)
            if role=='metric':
                timings.append((perf_counter_ns()-start)*.001)
            assert k==d['ids'][j,h]
            np.testing.assert_array_equal(u,d['u'][j,h+1,begin:])
            np.testing.assert_array_equal(d['u'][j,h+1,:begin],d['u'][j,0,:begin])
    return b,d,bank,timings,cpu


def group(d,b,ix):
    rows = {}
    y = d['outcome'][ix]
    launch = b['launch'][d['index'][ix]]
    for j,k in enumerate(('original',*learner.ROLES)):
        a,c = y[:,j,0],y[:,0,0]
        delta = a.astype(int)-c.astype(int)
        rows[k] = dict(legal=int(a.sum()),stable=int(y[:,j].all(1).sum()),first5=int(a[:5].sum()),
                       hit=int((d['approach'][ix,j,18]==1).sum()),
                       gained=d['index'][ix][a&~c].tolist(),lost=d['index'][ix][c&~a].tolist(),
                       without_best=int(delta.sum()-max([0]+[delta[launch==h].sum() for h in np.unique(launch)])))
    return rows


def report():
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(o.__file__) for o in (job,learner,prior.job.prior,native))
    start = process_time()
    b,d,bank,time,cpu = load(files)
    panels = [group(d,b,b['group'][103:]==g) for g in (0,1)]
    total = lambda k,s:sum(p[k][s] for p in panels)
    passed = (all(p['metric']['legal']>p['original']['legal'] for p in panels)
          and total('metric','stable')>=total('original','stable') and total('metric','legal')>total('time','legal'))
    return dict(advance=passed,panels=panels,cpu=cpu+process_time()-start,branches=int(d['branches'].sum()),
       examples=len(bank['source']),wins=int(bank['won'].sum()),decision_us=np.percentile(time,[50,90,100]).tolist(),
       pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['decision_us'],r['branches'],r['cpu'])
    for p in r['panels']:
        for k,v in p.items():
            print(k,*[len(q) if isinstance(q,list) else q for q in v.values()])
