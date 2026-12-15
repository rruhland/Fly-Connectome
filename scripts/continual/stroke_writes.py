"""CL294. Read interventions on the factual CL293 records."""
from copy import deepcopy
from pathlib import Path
from time import process_time
from . import stroke_credit_score as old
from .stroke_credit_score import trial,learner,digest,_read,_write

ROOT = Path('artifacts/cl294_stroke_writes')
MODES = ('online','frozen','no_wins','no_faults','reverse','rotate','recent')


def decision(prior,writes,r,i,mode='online',omit=None):
    m = deepcopy(prior)
    for launch,key,ids,k,y in writes:
        if (launch==omit or mode=='frozen' or mode=='no_wins' and y or mode=='no_faults' and not y or
            mode=='recent' and launch!=writes[-1][0]):
            continue
        j = (k+1)%len(ids) if mode=='rotate' else k
        m.write(key,ids[j],j,not y if mode=='reverse' else y)
    key,ids = old.inputs(m,r,i)
    k = m.select(key,ids)
    v = r['states'][i]
    y = v['award'][v['rank'][k]]
    return dict(rank=k,won=y[0],stable=all(y))


def records(practice,group,history,i):
    prior = old.train(practice,'online',i)
    past = []
    results = []
    for r,h in zip(group,history,strict=True):
        assert h['index']==r['index']
        prev = [w for w in past if w[0]!=r['launch']]
        d = {k:decision(prior,prev,r,i,k) for k in MODES}
        for k in ('online','frozen'):
            assert h['entries'][k]==d[k]
        ids = old.inputs(prior,r,i)[1]
        x = d['online']
        choices = {launch:decision(prior,prev,r,i,omit=launch) for launch in sorted({w[0] for w in prev})}
        used = []
        for launch,key,options,j,won in prev:
            if options[j] in ids:
                used.append(dict(launch=launch,demo=options[j],won=won,chosen=options[j]==ids[x['rank']]))
        results.append(dict(launch=r['launch'],index=r['index'],roles=d,choice=ids[x['rank']],earlier=used,
                         omitted={str(k):v for k,v in choices.items() if v!=x}))
        past.append((r['launch'],*old.inputs(prior,r,i),x['rank'],x['won']))
    return results


def summary(rows,k):
    a = [r['roles']['online'] for r in rows]
    b = [r['roles'][k] for r in rows]
    return dict(won=sum(v['won'] for v in b),stable=sum(v['stable'] for v in b),
        changed=sum(x['rank']!=y['rank'] for x,y in zip(a,b,strict=True)),
        gained=sum(y['won'] and not x['won'] for x,y in zip(a,b,strict=True)),
        lost=sum(x['won'] and not y['won'] for x,y in zip(a,b,strict=True)))


def report():
    start = process_time()
    meta = old.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',meta,Path(old.__file__),Path(learner.__file__),Path(trial.__file__)}
    ref = _read(meta)
    assert all(digest(k)==v for k,v in ref['pins'].items())
    (practice,b,c),_,_,_ = trial.load(files)
    out = {}
    for i,k in enumerate(('original','prepared')):
        history = ref['scores'][k]['records']
        groups = [records(practice,g,h,i) for g,h in zip((b,c),history,strict=True)]
        scores = {role:[summary(g,role) for g in (*groups,sum(groups,[]))] for role in MODES}
        out[k] = dict(scores=scores,records=groups)
    return dict(scores=out,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'])
    for name,v in d['scores'].items():
        print(name,[(k,list(s[-1].values())) for k,s in v['scores'].items()])
        for r in sum(v['records'],[]):
            if r['roles']['online']['won'] and not r['roles']['frozen']['won']:
                print(r['launch'],r['choice'],r['roles']['online'],r['omitted'],r['earlier'])
