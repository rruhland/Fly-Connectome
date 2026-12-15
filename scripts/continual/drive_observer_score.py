"""CL235. Score causal inference and paired awards on fixed native inputs."""
from pathlib import Path
from time import process_time
import numpy as np
from . import drive_practice as practice,drive_observer as skill,drive_switch_score as source
from .drive_practice import ROOT,native,job,digest,_read,_write


def load(files):
    parts = []
    cpu = 0.
    for j in range(4):
        p = ROOT/f'trial-{j}.npz'
        parts.append(native.checked(p,files))
        cpu += _read(p.with_suffix('.json'))['cpu']
    order = np.argsort(np.concatenate([d['index'] for d in parts]))
    data = {k:np.concatenate([d[k] for d in parts])[order] for k in parts[0]}
    np.testing.assert_array_equal(data['index'],np.arange(103))
    return data,cpu


def fit(data):
    ix = np.arange(len(data['index']))
    wins = data['won'][:,0]
    return {k:skill.practice(data['q'][ids],data['ref'][ids]) for k,ids in
         dict(one=ix[:1],eight=ix[:8],wins=ix[wins],faults=ix[~wins],full=ix).items()}


def classify(model,d,limits):
    n = len(d['index'])
    q = d['q'][:,:,0,:6].reshape(4*n,6,5)
    ref = np.repeat(d['ref'],4,axis=0)
    u = np.repeat(d['u'][:,0,:5],4,axis=0)
    err = skill.errors(model,q,ref,u,limits)
    return skill.choose(err).reshape(n,4),err.reshape(n,4,4)


def compare(a,base,launch):
    r = source.diff(a,base,launch)
    delta = a.astype(int)-base.astype(int)
    r['without_best'] = int(delta.sum()-max([0]+[delta[launch==k].sum() for k in np.unique(launch)]))
    return r


def stats(d,z,ix,acts,costs=None):
    values = d['outcome'][ix]
    base = values[:,:,0]
    chosen = values[np.arange(len(values))[:,None],np.arange(4),acts[ix]]
    launch = z['launch'][ix]
    cases = []
    for k in range(4):
        legal,prior = chosen[:,k,0],base[:,k,0]
        row = dict(legal=compare(legal,prior,launch),stable=compare(chosen[:,k].all(1),base[:,k].all(1),launch),
                   first5=int(legal[:5].sum()),choices=acts[ix,k].tolist())
        if costs is not None:
            row['inferred'] = np.bincount(costs[ix,k].argmin(1),minlength=4).tolist()
        cases.append(row)
    return dict(total=int(chosen[...,0].sum()),stable=int(chosen.all(2).sum()),cases=cases)


def evaluate(d,z,limits,models):
    np.testing.assert_array_equal(d['q'][:,:,4:,:7],np.repeat(d['q'][:,:,:1,:7],3,axis=2))
    cases = {k:(np.full((len(z['launch']),4),v),None) for k,v in
             dict(unchanged=0,lead1=4,lead2=5,lead3=6).items()}
    for k,m in dict(simple=None,**models).items():
        cases[k] = classify(m,d,limits)
    panels = [{k:stats(d,z,z['index'][:,0]//16==g,*v) for k,v in cases.items()} for g in (0,1)]
    totals = {k:sum(p[k]['total'] for p in panels) for k in cases}
    passed = (all(p['full']['cases'][k]['legal']['net']>=2 for p in panels for k in (1,3))
              and all(len(p['full']['cases'][0]['legal']['lost'])<=1 for p in panels)
              and totals['full']>max(totals[k] for k in ('unchanged','lead1','lead2','lead3','simple')))
    return dict(panels=panels,totals=totals,advance=passed)


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',source.ROOT/'results.json'}
    files.update(Path(o.__file__) for o in (practice,skill,skill.dynamics,source,native,job,native.history))
    data,cpu = load(files)
    d,z,limits,_ = source.load(files)
    assert not set(data['launch'])&set(z['launch'])
    models = fit(data)
    result = evaluate(d,z,limits,models)
    return dict(**result,samples={k:[m.samples for m in v] for k,v in models.items()},cpu=cpu+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['totals'],r['samples'],r['cpu'])
    for p in r['panels']:
        for k,s in p.items():
            print(k,s['total'],s['stable'],[j['legal']['total'] for j in s['cases']],
                  [j['stable']['total'] for j in s['cases']])
        for j in p['full']['cases']:
            print(j['inferred'],j['first5'],j['legal'])
