"""CL410. Verify each update and held-out transfer without exposing other outcomes."""
from pathlib import Path
import numpy as np
from . import random_credit_trials as trial
from .random_credit_trials import ROOT,ROLES,job,skill,fit,digest,_read,_write


def stats(rows):
    def count(k):
        legal,hit,stable,save,loss = 0,0,0,[],[]
        for r in rows:
            v = r['outcomes'][ROLES.index(k)]
            if bool(v['side'])!=bool(r['outcomes'][0]['side']):
                (save if v['side'] else loss).append([r['id'],r['leg']])
            legal += bool(v['side'])
            hit += v['hit']
            stable += v['stable']
        return dict(n=len(rows),legal=legal,hit=hit,stable=stable,saved=save,lost=loss)
    return {k:count(k) for k in ROLES}


def assess(groups):
    v = groups['all']
    def improves(k):
        return (v[k]['legal']>=v['zero']['legal']+3 and v[k]['stable']>v['zero']['stable'] and
                all(groups[j][k]['legal']>groups[j]['zero']['legal'] for j in ('later_A','later_B')))
    return dict(learn=improves('learn') and v['learn']['legal']>max(v[k]['legal'] for k in
                ('broken','reverse','constant')),constant=improves('constant'))


def report():
    files = {Path(__file__),Path(trial.__file__)}
    ids,keys,values = fit.load(files)
    train = keys[::16],values[::16]
    seen = set(ids[:,0])
    observer = job.motor.Motor(False).observer
    costs = []
    for slot in range(2):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        rows = d['rows']
        costs.append(dict(cpu=d['cpu'],branches=sum(r['branches'] for r in rows)))
        assert seen.isdisjoint(r['id'] for r in rows)
        seen.update(r['id'] for r in rows)
        for r,(i,j,uid,s,h,sign) in zip(rows,trial.inputs(slot,files),strict=True):
            assert (i,j,uid)==(r['i'],r['leg'],r['id'])
            query,u = trial.read(observer,train,h,sign)
            np.testing.assert_array_equal(query,r['query'])
            x = skill.key(query)
            if slot:
                actions = trial.test(models,x,u)
            else:
                assert r['legal']==bool(r['outcomes'][0]['side'])
                y,frac = skill.perturb(u,np.asarray(r['before']),np.asarray(r['draw']))
                np.testing.assert_array_equal(frac,r['fraction'])
                actions = y[None]
            np.testing.assert_array_equal(actions,r['commands'])
            np.testing.assert_array_equal(actions[:,16:],np.repeat(u[None,16:],len(actions),axis=0))
        if slot==0:
            models = skill.train(rows)
            support = np.array([r['fraction'] for r in rows])
            practice = dict(n=len(rows),wins=sum(r['legal'] for r in rows),support=support.mean(axis=0).tolist(),
                first_contact=min(r['outcomes'][0]['tick'] for r in rows if r['outcomes'][0]['hit']),
                samples={k:m.count for k,m in models.items()})
            assert practice['first_contact']>=16.
    groups = dict(all=stats(rows),opening=stats([r for r in rows if not r['leg']]),
        later_A=stats([r for r in rows if r['leg'] and r['i']<8]),later_B=stats([r for r in rows if r['leg'] and r['i']>=8]))
    return dict(costs=costs,practice=practice,groups=groups,decision=assess(groups),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(ROLES)
    print(d['practice'],d['costs'])
    for k,v in d['groups'].items():
        print(k,[(x['legal'],x['stable'],x['hit'],len(x['saved']),len(x['lost'])) for x in v.values()])
    print(d['decision'])
