"""Reconstruct the practice policy and separate attainable support from earned wins."""
from pathlib import Path
import numpy as np
from . import motion_span_trials as trial
from .motion_span_trials import ROOT,prior,skill,job,digest,_read,_write


def movement(r):
    q = np.asarray(r['encoders'])
    ticks = [v.get('tick',np.inf) for v in r['outcomes']]
    n = np.maximum(0,np.ceil(np.minimum(19.,np.minimum(ticks[0],ticks))).astype(int)-1)
    return np.where(np.arange(18)[None,:]<n[:,None],abs(q-q[0]).max(axis=2),0.).max(axis=1)


def evaluate(rows,roles,groups):
    metrics = {}
    legal = np.array([[bool(v['side']) for v in r['outcomes']] for r in rows])
    hit = np.array([[v['hit'] for v in r['outcomes']] for r in rows])
    stable = np.array([[v['stable'] for v in r['outcomes']] for r in rows])
    assert not (stable&~legal).any() and not (legal&~hit).any()
    change = np.stack([movement(r) for r in rows])
    keys = [[r['id'],r['leg']] for r in rows]
    def ids(mask):
        return [k for k,on in zip(keys,mask,strict=True) if on]
    for name,cols in list(zip(roles,([i] for i in range(len(roles)))))+list(groups.items()):
        win = legal[:,cols].any(axis=1)
        robust = stable[:,cols].any(axis=1)
        motion = change[:,cols]
        rescue = robust&~legal[:,0]
        metrics[name] = dict(legal=int(win.sum()),hit=int(hit[:,cols].any(axis=1).sum()),stable=int(robust.sum()),
            saves=ids(win&~legal[:,0]),displaced=ids(~win&legal[:,0]),rescues=ids(rescue),
            large_rescues=ids(~legal[:,0]&(stable[:,cols]&(motion>=.1)).any(axis=1)),
            peak_quantiles=np.quantile(motion,[.1,.5,.9,1.]).tolist())
    return metrics


def assess(groups):
    v = groups['all']['ordered']
    support = len(v['rescues'])>=6 and len(v['large_rescues'])>=2 and all(
        len(groups[k]['ordered']['rescues'])>=2 for k in ('A','B'))
    shuffled = groups['all']['shuffled']
    return dict(support=support,temporal=support and len(v['rescues'])>len(shuffled['rescues']) and
                v['stable']>shuffled['stable'])


def collect(root=ROOT,policy=None):
    files = {Path(__file__),Path(trial.__file__)}
    seen,train,success,modes = trial.training(files)
    if policy is not None:
        seen.update(policy.prepare(files))
    observer = job.motor.Motor(False).observer
    inputs = prior.inputs(int(policy is not None),files)
    assert seen.isdisjoint({v[2] for v in inputs})
    rows,costs = [],[]
    for slot in range(4):
        path = root/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        costs.append(dict(cpu=d['cpu'],branches=sum(v['branches'] for v in d['rows'])))
        for r,(i,j,uid,s,h,sign) in zip(d['rows'],inputs[slot::4],strict=True):
            assert (i,j,uid)==(r['i'],r['leg'],r['id'])
            query,u = prior.read(observer,train,h,sign)
            np.testing.assert_array_equal(query,r['query'])
            actions = skill.variations(modes,query,u,success) if policy is None else policy.read(modes,query,u)
            np.testing.assert_allclose(actions,r['commands'],rtol=0,atol=1e-12)
            rows.append(r)
    return sorted(rows,key=lambda r:(r['i'],r['leg'])),dict(costs=costs,examples=len(success[0]),
        first_hit=min(v['tick'] for r in rows for v in r['outcomes'] if v['hit']),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


def report():
    rows,summary = collect()
    roles = ['base','successful']+[f'{p}{i}{s}' for p in ('mode','shuffle') for i in range(6) for s in '+-']
    def stats(rs):
        return evaluate(rs,roles,dict(ordered=list(range(2,14)),shuffled=list(range(14,26))))
    groups = dict(all=stats(rows),A=stats([r for r in rows if r['i']<12]),B=stats([r for r in rows if r['i']>=12]))
    return dict(summary,groups=groups,decision=assess(groups))


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['examples'],d['costs'],d['first_hit'])
    for k,v in d['groups'].items():
        print(k)
        for name in ('base','successful','ordered','shuffled'):
            r = v[name]
            print(name,*(r[j] for j in ('hit','legal','stable')),*(len(r[j]) for j in
                ('saves','displaced','rescues','large_rescues')),np.round(r['peak_quantiles'],4))
    print(d['decision'])
