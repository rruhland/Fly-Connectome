"""Verify CL223 outcome and supervision timing. Teacher states only for scoring."""
from pathlib import Path
from time import process_time
import numpy as np
from . import path_score as prior, arrival_trials as job
from .arrival_trials import ROOT,digest,_read,_write


def load(files):
    _,b,m,ref,_,_ = prior.load(files)
    files.add(Path(prior.__file__))
    parts = []
    cpu = 0.
    for slot in range(4):
        f = ROOT/f'trial-{slot}.npz'
        meta = f.with_suffix('.json')
        files.update([f,meta])
        j = _read(meta)
        assert all(digest(k)==v for k,v in j['pins'].items())
        if slot:
            assert counts==j['counts']
        counts = j['counts']
        cpu += j['cpu']
        with np.load(f) as z:
            parts.append(dict(z))
    ix = np.argsort(np.concatenate([z['index'] for z in parts]))
    r = {k:np.concatenate([z[k] for z in parts])[ix] for k in parts[0]}
    np.testing.assert_array_equal(r['index'],ref['index'])
    for key in ('outcome','approach'):
        np.testing.assert_array_equal(r[key][:,:2],ref[key][:,:2])
    for i,u in zip(r['index'],r['u']):
        sl = slice(b['start_pad'][i],14-b['lead'][i])
        assert np.all(u[:,sl]==u[0,sl])
    return b,m,ref,r,counts,cpu


def errors(pred,target):
    e = pred-target
    dist = 1000*np.linalg.norm(e[:,:3]*[1.,1.,4.],axis=1)
    return dict(median_abs=np.median(abs(e),axis=0).tolist(),bias=np.median(e,axis=0).tolist(),
                median_mm=float(np.median(dist)),mean_mm=float(np.mean(dist)),first5_mm=float(np.mean(dist[:5])))


def advantage(y,x,launch):
    diff = y.astype(int)-x.astype(int)
    return int(diff.sum()-max(0,max(diff[launch==g].sum() for g in np.unique(launch))))


def panel(b,m,ref,r,ids):
    i = ids+103
    launch = b['launch'][i]
    y = r['outcome'][ids]
    oracle = []
    for k in i:
        x,v,t = job.p.cross(*job.job.contact(b,m,k,0))
        oracle.append(np.r_[x[0],x[2],t,v])
    target = np.stack(oracle)
    base = b['estimate'][i].copy()
    base[:,2] = b['cue'][i,2]
    scores = dict(old=errors(base,target))
    for k in ('physics','eight','some','recent','bias','wins','faults','frozen','online','clock'):
        scores[k] = errors(r[k][ids],target)
    available = r['tick'][ids]>=0
    stats = dict(n=len(y),launches=len(set(launch)),labels=int(available.sum()),errors=scores,
                 old_first=int(ref['outcome'][ids,22,0].sum()),mixed=int(y[:,1,0].sum()),
                 mixed_stable=int(y[:,1].all(1).sum()))
    for k,s in (('physics',[2]),('clock',[3]),('online',[4]),('frozen',[5]),('four',slice(5,9))):
        hit = r['approach'][ids][:,s,18]==1
        z = y[:,s]
        stats[k] = dict(hit=int(hit.any(1).sum()),first5=int(z[:5,0,0].sum()),
            legal=prior.metrics(z[:,:,0],y[:,1,0],m['outcome'][i,:11,0].any(1)),
            stable=prior.metrics(z.all(2),y[:,1].all(1),m['outcome'][i,:11].all(2).any(1)))
    stats['margin'] = [advantage(y[:,4,0],y[:,k,0],launch) for k in (2,5)]
    stats['online_pass'] = min(stats['margin'])>0 and all(y[:,4].all(1).sum()>=y[:,k].all(1).sum() for k in (2,5))
    return stats


def report():
    start = process_time()
    files = {Path(__file__),Path(job.__file__),ROOT/'PROTOCOL.md'}
    b,m,ref,r,counts,cpu = load(files)
    panels = [panel(b,m,ref,r,np.flatnonzero(b['group'][103:]==g)) for g in (0,1)]
    passed = [role for role in ('physics','clock','frozen','online')
              if all(z[role]['legal']['first']>z['old_first'] and len(z['four']['stable']['new'])>=3 for z in panels)]
    return dict(panels=panels,counts=counts,passed=passed,online_pass=all(z['online_pass'] for z in panels),
        branches=int(len(r['index'])*13+2*r['outcome'][:,2:,0].sum()),cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    rec = report()
    _write(ROOT/'results.json',rec)
    print(rec['counts'],rec['cpu'],rec['branches'],rec['passed'],rec['online_pass'])
    for z in rec['panels']:
        print(z['n'],z['labels'],z['mixed'],z['mixed_stable'],z['margin'])
        for k,v in z['errors'].items():
            print(k,round(v['median_mm'],1),round(1000*v['median_abs'][2],2))
        for k in ('physics','clock','online','frozen','four'):
            a = z[k]
            print(k,a['hit'],a['first5'],[(a[r]['any'],len(a[r]['new']),len(a[r]['absent']),len(a[r]['beyond'])) for r in ('legal','stable')])
