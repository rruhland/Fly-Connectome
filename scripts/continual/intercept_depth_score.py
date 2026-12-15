"""CL237. Include infeasible depth proposals and compare matched coverage."""
from pathlib import Path
from time import process_time
import numpy as np
from . import intercept_depth as job
from .intercept_depth import ROOT,history,native,motor,digest,_read,_write


def measure(ids,launch,y,hit,depth,baseline):
    nominal = y[...,0].any(1)
    stable = y.all(2).any(1)
    r = dict(hit=int(hit.sum()),touch=int(hit.any(1).sum()),legal=int(nominal.sum()),
             stable=int(stable.sum()),contact_depth=depth[hit].tolist())
    for key,win,base in (('legal',nominal,baseline[...,0].any(1)),
                          ('stable',stable,baseline.all(2).any(1))):
        r[key+'_adds'] = ids[win&~base].tolist()
        r[key+'_lost'] = ids[~win&base].tolist()
    r['new_launches'] = np.unique(launch[stable&~baseline[...,0].any(1)]).tolist()
    return r


def report():
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK}
    files.update(Path(o.__file__) for o in (job,native,history,history.trial,motor,motor.path))
    start = process_time()
    test,_ = history.load(files)
    parts = []
    cpu = 0.
    for k in range(4):
        f = ROOT/f'trial-{k}.npz'
        parts.append(native.checked(f,files))
        cpu += _read(f.with_suffix('.json'))['cpu']
    ix = np.argsort(np.concatenate([v['index'] for v in parts]))
    d = {k:np.concatenate([v[k] for v in parts])[ix] for k in parts[0]}
    ids = np.flatnonzero(job.selected(test['forecast']))
    assert len(ids)==14
    np.testing.assert_array_equal(ids,d['index'])
    params = motor.Motor().params
    region = (params['x'][:,1]>=-1.5)&(params['x'][:,2]<1.10)
    for j,i in enumerate(ids):
        np.testing.assert_array_equal(job.bands(params,test['meta'][i]),d['bands'][j])
        for h,(a,b) in enumerate(d['bands'][j]):
            y = d['target'][j,4*h:4*h+4,2]
            bins = np.linspace(a,b,5)
            assert np.all(~np.isfinite(y)|((y>=bins[:-1]-1.e-10)&(y<=bins[1:]+1.e-10)))
    valid = d['count'][...,4].astype(bool)
    np.testing.assert_array_equal(valid,np.isfinite(d['target'][...,0]))
    assert not d['outcome'][~valid].any()
    y = test['outcome'][ids,:4]
    a = test['approach'][ids,:4]
    launch = test['launch'][ids]
    prior = measure(ids,launch,y,a[:,:,18]==1,a[:,:,2],y)
    later = test['index'][:,2]>1
    uncovered = ~test['outcome'][:,:4,0].any(1)
    rows = {}
    for k,name in enumerate(('front','donor')):
        s = slice(4*k,4*k+4)
        a = d['approach'][:,s]
        count = d['count'][:,s]
        rows[name] = dict(**measure(ids,launch,d['outcome'][:,s],a[:,:,18]==1,a[:,:,2],y),
                          options=count.sum((0,1)).tolist(),inputs=(count.sum(1)>0).sum(0).tolist())
    wins = [len(r['new_launches']) for r in rows.values()]
    return dict(ids=ids.tolist(),launch=launch.tolist(),uncovered_later=int((uncovered&later)[ids].sum()),
       all_later=int((uncovered&later).sum()),demos_in_front=int(region.sum()),original=prior,**rows,
       advance=wins[0]>=2 and wins[0]>wins[1],branches=int(y[...,0].size+valid.sum()+2*(y[...,0].sum()+d['outcome'][...,0].sum())),
       cpu=cpu+process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    results = report()
    _write(ROOT/'results.json',results)
    print({k:v for k,v in results.items() if k not in ('pins','original','front','donor')})
    for k in ('original','front','donor'):
        r = results[k]
        print(k,{a:b for a,b in r.items() if a!='contact_depth'})
        if r['hit']:
            print(np.percentile(r['contact_depth'],[0,50,100]))
