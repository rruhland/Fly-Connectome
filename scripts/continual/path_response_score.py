"""CL231. Compare scheduled encoder and blade errors without adapting on test."""
from pathlib import Path
from time import process_time
import numpy as np
from . import path_response as skill,path_response_trials as job
from .path_response_trials import ROOT,old,history,bank,motor,digest,_write,_read


def demonstrations(files):
    _,b,_,pins = old.load()
    files.update(pins)
    files.update([motor.BANK,old.capture.ROOT/'checks.json',old.capture.DATA])
    assert all(digest(f)==v for f,v in _read(old.capture.ROOT/'checks.json')['pins'].items())
    model = motor.Motor()
    paths = bank(files,model)
    ids = _read(job.PREV.parent/'cl222_path_condition/trial-0.json')['bank']
    with np.load(old.capture.DATA) as data:
        q = data['q']
    for r,(i,h) in zip(paths,ids,strict=True):
        assert i<103 and r['index']==i
        r['source'] = skill.interpolate(q[i,h],60*r['t']-b['lead'][i])
        assert np.isfinite(r['source']).all()
    return paths,model.limits,b


def load(files):
    paths,limits,b = demonstrations(files)
    tests,_ = history.load(files)
    parts = []
    cpu = 0.
    for j in range(4):
        f = ROOT/f'trial-{j}.npz'
        parts.append(job.checked(f,files))
        cpu += _read(f.with_suffix('.json'))['cpu']
    order = np.argsort(np.concatenate([r['index'] for r in parts]))
    d = {k:np.concatenate([r[k] for r in parts])[order] for k in parts[0]}
    np.testing.assert_array_equal(d['index'],np.arange(165))
    np.testing.assert_array_equal(d['meta'][103:],tests['meta'])
    np.testing.assert_array_equal(d['won'][103:],tests['outcome'][:,:4,0])
    assert not set(tests['launch'])&set(b['launch'][:103])
    rows = []
    for i,h in np.ndindex(d['won'].shape):
        j,clock,*delta = d['meta'][i,h]
        r = paths[int(j)]
        if i<103:
            assert b['launch'][i]!=b['launch'][r['index']]
        initial = d['initial'][i]
        row = skill.features(r,initial,clock,np.array(delta),limits,r['source'])
        n = int(b['lead'][i] if i<103 else tests['lead'][i-103])+32
        if i>=103:
            u = motor.path.adapt(r,np.array(delta),clock,initial[5:],limits)
            np.testing.assert_allclose(u[:n],tests['commands'][i-103,h,:n],atol=1.e-10,rtol=0)
        row.update(index=i,h=h,panel=-1 if i<103 else tests['index'][i-103,0]//16,
                   later=i>=103 and tests['index'][i-103,2]>1,won=d['won'][i,h],overtime=row['tick']>n,
                   measured=skill.interpolate(d['q'][i,h],row['tick']) if row['tick']<=n else np.full(5,np.nan))
        rows.append(row)
    z = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    z['valid'] = np.isfinite(z['measured']).all(1)
    return z,cpu


def fit(z):
    models = {}
    for role,subset in dict(eight=z['index']<8,first=z['h']==0,wins=z['won'],faults=~z['won'],
                            full=z['index']<103).items():
        m = models[role] = skill.Response()
        for i in np.flatnonzero((z['panel']==-1)&subset):
            m.observe(z['x'][i],z['measured'][i]-z['target'][i])
    return models


def errors(q,true,arm):
    diff = arm.pose(q)-arm.pose(true)
    center = np.linalg.norm(diff[:,:3],axis=1)*1000
    normal = np.linalg.norm(diff[:,3:],axis=1)
    return dict(center=float(center.mean()),normal=float(normal.mean()),mm=np.percentile(center,[50,90]).tolist(),
                joint=np.mean(np.abs(q-true),axis=0).tolist())


def count(z,ix):
    missing = ix&~z['valid']
    return dict(total=int(ix.sum()),wins=int(z['won'][ix].sum()),missing=int(missing.sum()),
                missing_wins=int(z['won'][missing].sum()),overtime=int(z['overtime'][ix].sum()))


def score(z,models,ix,arm):
    v = ix&z['valid']
    pred = {k:z[k][v] for k in ('source','target','endpoint','recent')}
    pred.update({k:pred['target']+m.predict(z['x'][v]) for k,m in models.items()})
    err = {k:errors(q,z['measured'][v],arm) for k,q in pred.items()}
    ok = [k for k in ('full','endpoint','recent') if err[k]['center']<.80*err['target']['center']
          and err[k]['normal']<=err['target']['normal']]
    if err['full']['center']>=min(err[k]['center'] for k in ('endpoint','recent')) and 'full' in ok:
        ok.remove('full')
    return dict(**count(z,ix),error=err,passed=ok)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),body.MODEL,ROOT/'PROTOCOL.md'}
    files.update(Path(o.__file__) for o in (body,skill,job,history,old,old.capture,motor,motor.path,history.trial))
    start = process_time()
    z,cpu = load(files)
    models = fit(z)
    arm = body.Arm()
    panels = [score(z,models,z['panel']==g,arm) for g in (0,1)]
    allowed = sorted(set.intersection(*(set(s['passed']) for s in panels)))
    subsets = {k:score(z,models,(z['panel']>=0)&v,arm) for k,v in dict(first=z['h']==0,
               later=z['later'],wins=z['won'],faults=~z['won']).items()}
    return dict(panels=panels,allowed=allowed,subsets=subsets,practice=count(z,z['panel']==-1),
        samples={k:m.n for k,m in models.items()},cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['practice'],r['samples'],r['allowed'],r['cpu'])
    for s in r['panels']:
        print({k:v for k,v in s.items() if k!='error'})
        for k,v in s['error'].items():
            print(k,round(v['center'],2),round(v['normal'],4),np.round(v['mm'],1),np.round(v['joint'],3))
