"""CL185. Test the same loaded motion predictor across ordinary and early schedules."""
from pathlib import Path
from time import process_time
import numpy as np
from . import loaded_travel as model,travel_samples as capture,drive_budget_score as prior
from . import early_faces as early,early_tracking as shifted
from .travel_samples import ROOT,_read,_write,digest


def load(files):
    data,b,_,pins = prior.load()
    files.update(pins)
    parts = []
    cpu = 0.
    for i in range(4):
        dest = ROOT/f'joints-{i}.npz'
        meta = dest.with_suffix('.json')
        log = _read(meta)
        assert all(digest(k)==v for k,v in log['pins'].items())
        files.update((dest,meta))
        cpu += log['cpu']
        with np.load(dest) as f:
            parts.append(dict(f))
    z = {k:np.concatenate([p[k] for p in parts]) for k in ('index','u','ref','q')}
    order = np.argsort(z['index'],kind='stable')
    z = {k:v[order] for k,v in z.items()}
    np.testing.assert_array_equal(z['index'],data['index'])
    limits = parts[0]['limits']
    assert all(np.array_equal(p['limits'],limits) for p in parts)
    return data,b,z,limits,cpu


def split(data,b):
    held = _read(early.ROOT/'results.json')['cases']
    excluded = {g['launch'] for g in held.values()}
    ix = data['index']
    launch = b['launch'][ix]
    test = (b['index'][ix,0]==1)&(data['role']>0)
    excluded.update(launch[b['index'][ix,0]==1].tolist())
    train = (data['role']==1)&~np.isin(launch,list(excluded))
    check = (ix==31)&(data['role']>0)
    assert np.all(launch[check]==held['17']['launch']) and not np.any(train&(test|check))
    return launch,train,test,check


def fit(data,b,z,limits):
    launch,train,_,_ = split(data,b)
    ids = np.flatnonzero(train)
    launches = list(dict.fromkeys(launch[ids].tolist()))
    steps = np.tile(np.arange(6,31,6),len(ids))
    ids = np.repeat(ids,5)
    x,fixed = model.features(z['q'][ids,0],z['ref'][ids],z['u'][ids],steps,limits)
    observed = z['q'][ids,steps,:2]
    full = model.Memory(x.shape[1])
    single = model.Memory(x.shape[1])
    models = {}
    from copy import deepcopy
    for k,game in enumerate(launches,1):
        pick = np.flatnonzero(launch[ids]==game)
        for mem,rows in ((full,pick),(single,pick[:5])):
            mem.update(x[rows],fixed['capped'][rows],observed[rows])
        if k in (1,8):
            models[str(k)] = deepcopy(full)
    models.update(all=full,single=single)
    return models,dict(launches=launches,branches=int(train.sum()),samples=len(ids),
                       missing=int(np.sum(~np.isfinite(observed).all(1))))


def grade(q,goal,hit,legal,stable,pred):
    valid = np.isfinite(q).all(1)
    keep = np.max(abs(pred-goal),axis=1)<=.45
    err = abs(pred[valid]-q[valid])
    def kept(y):
        return [int((keep&y).sum()),int(y.sum())]
    return dict(n=len(keep),kept=int(keep.sum()),missing=int((~valid).sum()),hits=kept(hit),
                legal=kept(legal),stable=kept(stable),mae=float(err.mean()),
                joints=err.mean(0).tolist(),p90=float(np.quantile(err,.90)))


def score(models,q,ref,u,t,limits,observed,goal,hit,legal,stable):
    x,p = model.features(q,ref,u,t,limits)
    for k,m in models.items():
        p[k] = m.read(x,p['capped'])
    p['nearest'] = models['all'].read(x,p['capped'],True)
    return {k:grade(observed,goal,hit,legal,stable,v) for k,v in p.items()}


def historical(models,data,z,limits,mask):
    ix = np.flatnonzero(mask)
    target = data['target'][ix]
    t = np.rint(target[:,0]*60).astype(int)
    return score(models,z['q'][ix,0],z['ref'][ix],z['u'][ix],t,limits,z['q'][ix,t,:2],
                 target[:,7:9],data['approach'][ix,18]==1,data['outcome'][ix,0],data['outcome'][ix].all(1))


def early_cases(models,limits,files):
    path = early.ROOT/'tracking.json'
    assert all(digest(k)==v for k,v in _read(path)['pins'].items())
    files.update([path,early.ROOT/'checks.json',early.ROOT/'results.json',early.ROOT/'tracking.npz',early.ROOT/'responses.npz'])
    data,_ = shifted.load()
    np.testing.assert_array_equal(data['limits'],limits)
    d,b,_,_,_ = early.trial.archives()
    cuts = early.trial.cuts(d,files)
    with np.load(early.ROOT/'tracking.npz') as f:
        tr = f['trace']
    def panel(control):
        use = np.flatnonzero(np.isin(data['role'],[1,3])&((data['index']==17)==control))
        i = data['index'][use]
        target = data['target'][use]
        start = early.LEAD-b['lead'][i]
        end = early.LEAD+np.rint(target[:,0]*60).astype(int)
        initial = b['at_cue'][i]
        np.testing.assert_allclose(initial[:,:5],tr[use,start,6:11],atol=1.e-8)
        # TT2160 has reused trace row zero, so reconstruct references from the command prefix.
        expected = np.stack([cuts[j]['ref'][:5] for j in i])
        for k in range(max(start)):
            expected = np.where((k<start)[:,None],
                    np.clip(expected+data['u'][use,k]*limits[0,:5],*limits[1:,:5]),expected)
        np.testing.assert_allclose(initial[:,5:],expected,atol=1.e-8)
        tape = np.stack([data['u'][j,s:s+int(max(end-start))] for j,s in zip(use,start,strict=True)])
        return score(models,initial[:,:5],initial[:,5:],tape,end-start,limits,tr[use,end,6:8],
                     target[:,7:9],data['approach'][use,18]==1,data['survived'][use,4],data['survived'][use].all(1))
    return panel(False),panel(True)


def report():
    files = {Path(o.__file__) for o in (model,capture,prior,early,shifted)}
    files.update([Path(__file__),ROOT/'PROTOCOL.md'])
    data,b,z,limits,cpu = load(files)
    start = process_time()
    models,train = fit(data,b,z,limits)
    _,_,test,check = split(data,b)
    later = historical(models,data,z,limits,test)
    known = historical(models,data,z,limits,check)
    hard,control = early_cases(models,limits,files)
    def preserved(r):
        return all(r[k][0]==r[k][1] for k in ('legal','stable'))
    passed = {k:bool(preserved(later[k]) and preserved(known[k]) and hard[k]['kept']<=.25*hard[k]['n'])
              for k in later}
    better = all(a['all']['mae']<=.85*min(a[k]['mae'] for k in ('capped','signed','reference')) for a in (later,hard))
    return dict(training=train,later=later,known=known,hard=hard,control=control,passed=passed,better=better,
                replay_cpu=cpu,score_cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['training'],r['replay_cpu'],r['score_cpu'],r['passed'],r['better'])
    for k in r['later']:
        print(k,[(round(s['mae'],4),s['kept'],s['legal'],s['stable']) for s in
                 [r[q][k] for q in ('later','known','hard','control')]])
