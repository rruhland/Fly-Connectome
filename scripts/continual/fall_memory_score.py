"""CL500 and CL503. Reissue matched writes for observed and supplied acceleration."""
from pathlib import Path
import json
import numpy as np
from . import fall_memory_trials as job, six_seconds_score as check
from .fall_memory_trials import learn,motor,skill,changes


def result(rows,a,b):
    deltas = [row[a]['flights']-row[b]['flights'] for row in rows]
    return dict(deltas=deltas,total=sum(deltas),without_best=sum(deltas)-max(deltas),
                transfers=sum(deltas)>max(0,max(deltas)))


def recorded(prior,field,files):
    rows = []
    for i in range(4):
        path = job.ROOT/f'online-{i}.json.gz'
        files.add(path)
        d,_ = check.audit.load(path)
        models = {name:field.initialize(name,prior) for name in field.ROLES}
        for t,(x,*_) in enumerate(d['record']['history']):
            if x is not None:
                assert not t%2
                for model in models.values():
                    model.observe(t-1,x)
        rows.append({name:model.parameters.tolist() for name,model in models.items()})
    return rows


def report(partition=False):
    provider = job
    if partition:
        from . import force_partition as provider
    ROOT,ROLES = provider.ROOT,provider.ROLES
    files = {Path(m.__file__) for m in (job,skill,learn,check,check.audit,motor,changes,provider)}
    prior = (provider if partition else skill).fit(learn.collection(learn.WARM))
    table = prior[0] if partition else prior
    extra = {}
    if partition:
        extra.update(parameters=[m.parameters.tolist() for m in prior],recorded=recorded(prior,provider,files))
    stride = job.study.snapshot.restore().stride
    cpu = 0.
    rows = []
    for i in range(4):
        panel = {}
        base = motor.ROOT/'online-{}.json.gz'.format(i) if i<2 else changes.ROOT/f'raw-{i-2}.json.gz'
        for role in ('supplied',*ROLES):
            path = base if role=='supplied' else ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            if role=='supplied':
                ref = d
                step = motor.Deferred(job.study.build('online',None,None)).step
                fall = None
            else:
                assert d['role']==role
                cpu += d['cpu']
                step,fall = provider.player(role,prior)
            assert all(ref[k]==d[k] for k in ('case','condition','profile_sha256','rig','release'))
            t = check.audit.inputs(ref,d)
            r = d['record']
            for (x,q,*_),u in zip(r['history'],r['tape']['actions'],strict=True):
                np.testing.assert_array_equal(step(x,np.asarray(q)),u[:5])
            stats = check.inspect(d,score,stride)
            stats['first_change'] = t if t<min(len(r['history']),len(ref['record']['history'])) else None
            if fall is not None:
                stats.update(final=fall.acceleration,n=fall.n,first_update=fall.first)
            panel[role] = stats
            print(i,role,stats['flights'],stats['first_change'],stats.get('final'),stats.get('first_update'))
        rows.append(panel)
    outcomes = {}
    for a in ('online','frozen'):
        contrasts = {b:result(rows,a,b) for b in ('supplied',*ROLES[1:]) if b!=a}
        ref = contrasts['supplied']
        outcomes[a] = dict(contrasts,replace=ref['total']>=0 and min(ref['deltas'])>=-1)
        if partition:
            outcomes[a]['passes'] = outcomes[a]['replace'] and all(contrasts[k]['transfers'] for k in ('cold','pooled'))
    print(outcomes,cpu)
    data = dict(rows=rows,outcomes=outcomes,prior=table.acceleration,samples=table.n,cpu=cpu,**extra,
                pins={str(f.resolve().relative_to(Path.cwd())):learn.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--partition',action='store_true')
    report(cli.parse_args().partition)
