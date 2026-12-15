"""CL232. Score fixed corrections and availability including all faults."""
from pathlib import Path
from time import process_time
import numpy as np
from . import path_correction as job
from .path_correction import ROOT,ROLES,fit,skill,digest,_read,_write


def changes(labels,base,j,launch):
    wins = labels[:,j]
    return dict(n=int(wins.sum()),saved=np.flatnonzero(wins&~base).tolist(),
                lost=np.flatnonzero(base&~wins).tolist(),launches=np.unique(launch[wins&~base]).tolist())


def performance(test,data,ix):
    hit,y = data['hit'],data['outcome']
    labels = dict(legal=y[...,0],stable=y.all(3),hit=hit)
    stats = {}
    for j,name in enumerate(ROLES):
        r = {}
        for k,values in labels.items():
            for kind,raw in [('first',values[:,:,0]),('any',values.any(2))]:
                s = raw&ix[:,None]
                r[kind+'_'+k] = changes(s,s[:,0],j,test['launch'])
            r[k] = int(values[ix,j].sum())
        r['changed'] = int((data['effort'][ix,j]>1.e-9).sum())
        r['mean_command_change'] = float(data['effort'][ix,j].mean())
        stats[name] = r
    return stats


def verdict(panels,all_cases):
    def gains(s,k):
        return s['compensate'][k]['n']-s['original'][k]['n']
    first = all(gains(s,'first_legal')>0 for s in panels) and gains(all_cases,'first_stable')>=0
    key = 'any_stable'
    additions = lambda r:len(r[key]['launches'])
    n = additions(all_cases['compensate'])
    practice = (n>=3 and all(additions(s['compensate'])>0 for s in panels)
                and all(n>additions(all_cases[k]) for k in ROLES[2:]))
    return dict(first=first,practice=practice)


def tracking(z,tests,data,arm):
    ix = z['panel']>=0
    targets = z['target'][ix]
    q = data['q'].transpose(0,2,1,3,4).reshape(-1,len(ROLES),47,5)
    readings = np.array([[skill.interpolate(path,t) for path in row]
                         for t,row in zip(z['tick'][ix],q,strict=True)])
    good = z['valid'][ix]
    np.testing.assert_array_equal(readings[good,0],z['measured'][ix][good])
    valid = np.isfinite(readings).all(2)&good[:,None]
    panels = np.repeat(tests['index'][:,0]//16,4)
    scores = []
    for g in (0,1):
        stats = {}
        for j,name in enumerate(ROLES):
            paired = (panels==g)&valid[:,j]
            err = [fit.errors(readings[paired,k],targets[paired],arm) for k in (0,j)]
            stats[name] = dict(n=int(paired.sum()),before=err[0],after=err[1])
        scores.append(stats)
    return scores


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),body.MODEL}
    files.update(Path(o.__file__) for o in (job,fit,skill,body,job.job,job.motor.path))
    paths,limits,model,test,earlier,random = job.prepare(files)
    z,_ = fit.load(files)
    cpu = 0.
    parts = []
    for k in range(4):
        f = ROOT/f'trial-{k}.npz'
        parts.append(job.job.checked(f,files))
        cpu += _read(f.with_suffix('.json'))['cpu']
    order = np.argsort(np.concatenate([v['index'] for v in parts]))
    data = {k:np.concatenate([v[k] for v in parts])[order] for k in parts[0]}
    np.testing.assert_array_equal(data['index'],np.arange(62))
    np.testing.assert_array_equal(data['outcome'][:,0,:,0],test['outcome'][:,:4,0])
    np.testing.assert_array_equal(data['outcome'][:,0].all(2),test['outcome'][:,:4].all(2))
    for i in range(62):
        # Recover exact replay starting values instead of the rounded game packet.
        ix = test['index'][i]
        f = job.job.PREV/f'cuts-{ix[0]%4}.npz'
        with np.load(f) as d:
            k, = np.flatnonzero((d['index']==ix).all(1))
            initial = np.r_[d['q'][k,:5],d['ref'][k,:5]]
        u,change = job.programs(model,paths,limits,initial,test['meta'][i],earlier[i],random[i])
        np.testing.assert_array_equal(data['change'][i],change)
        n = 32+test['lead'][i]
        u = u[:,:,:n].copy()
        np.testing.assert_allclose(u[0],test['commands'][i,:4,:n],atol=1.e-10,rtol=0)
        u[0] = test['commands'][i,:4,:n]
        np.testing.assert_allclose(data['effort'][i],np.linalg.norm(u-u[:1],axis=(2,3)),atol=1.e-12)
    panel = test['index'][:,0]//16
    panels = [performance(test,data,panel==g) for g in (0,1)]
    later = performance(test,data,test['index'][:,2]>1)
    overall = performance(test,data,panel>=0)
    y = data['outcome'][...,0]
    return dict(panels=panels,later=later,overall=overall,verdict=verdict(panels,overall),
        tracking=tracking(z,test,data,body.Arm()),index=test['index'].tolist(),launch=test['launch'].tolist(),
        branches=int(y.size+2*y.sum()),cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['verdict'],r['cpu'],r['branches'])
    for s in [*r['panels'],r['later'],r['overall']]:
        for k,p in s.items():
            print(k,p['hit'],p['legal'],p['stable'],p['changed'],round(p['mean_command_change'],3),
                  *[(p[v]['n'],len(p[v]['saved']),len(p[v]['lost']),len(p[v]['launches']))
                  for v in ('first_legal','first_stable','any_legal','any_stable')])
    for s in r['tracking']:
        print([(k,r['n'],round(r['before']['center'],2),round(r['after']['center'],2)) for k,r in s.items()])
