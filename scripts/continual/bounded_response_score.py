"""CL379. Compare the same motion windows before and after four task switches."""
from copy import deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import bounded_response as bounded,recursive_encoders_score as prior
from .recursive_encoders_score import trial,logs,paths,digest,_write,model,score

ROOT = Path('artifacts/cl379_bounded_response')
FIXED = (*prior.BASE,'linear','uniform')


def drop(q,ref,trained,linear):
    live,cold = deepcopy(trained),bounded.Memory()
    controls = {**prior.BASE,'linear':linear,'uniform':bounded.Memory(),
                'frozen':trained,'online':live,'cold':cold}
    rows = []
    for t in range(1,len(q)):
        if t>=2:
            for m in (live,cold):
                m.step(q[t-1],q[t-1]-q[t-2],ref[t-1],ref[t]-ref[t-1],q[t]-q[t-1])
        if t+6>=len(q):
            continue
        steps = np.diff(ref[t:t+7],axis=0)
        row = {k:model.rollout(m,q[t],q[t]-q[t-1],ref[t],steps).tolist() for k,m in controls.items()}
        rows.append(dict(**row,label=[q[t+6].tolist(),(q[t+6]-q[t+5]).tolist()]))
    return rows,live


def compare(groups,stats):
    def ratio(role,key):
        g = groups[role]
        return g['all'][key]/min(g[k][key] for k in FIXED)
    passed = ratio('pool','position')<=.85 and ratio('pool','velocity')<1 and ratio('effect','position')<1
    def transfer(name):
        early = stats['pool']['early']
        return (early[name]['position']<min(early[k]['position'] for k in (*FIXED,'cold'))
            and all(stats[p]['all'][name]['position']<stats[p]['all']['cold']['position'] for p in ('A','B')))
    return dict(passed=passed,transferred=transfer('online'),frozen_pass=transfer('frozen'))


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(m.__file__) for m in (model,bounded,prior,trial,trial.plan,paths,logs,logs.wrist,
                                            logs.play,trial.old))
    ref = paths.load(files,prior.ROOT/'results.json.gz')
    samples = list(trial.cases(files))
    linear = model.Memory(False)
    def create(nonlinear=True):
        return bounded.Memory() if nonlinear else linear
    with patch.object(model,'Memory',create):
        models,ids,latency = prior.fit(files,{r['launch'] for r,p,t in samples})
    assert ref['launches']==ids and ref['updates']==models['all'].n
    models['uniform'] = bounded.Memory()
    wrist = []
    for i in range(4):
        d = paths.load(files,logs.wrist.ROOT/f'case-{i}.json.gz')
        case, = [r for r in d['rows'] if r['role']=='online']
        q,reference = np.array([v[1:3] for v in case['history']]).transpose(1,0,2)
        data,models[f'after{i}'] = drop(q,reference,models['all'],linear)
        wrist.append(data)
        for a,b in zip(data,ref['drops'][i],strict=True):
            assert all(a[k]==b[k] for k in (*prior.BASE,'linear','label'))
    estimates = prior.table(files,models,samples)
    for r,a in zip(estimates,ref['table'],strict=True):
        assert r['key']==a['key']
        for role,group in r['pair'].items():
            assert all(group[k]==a['pair'][role][k] for k in (*prior.BASE,'linear','label'))
    groups = {role:score([r['pair'][role] for r in estimates]) for role in ('normal','shared','effect')}
    groups['pool'] = score([r['pair'][k] for r in estimates for k in ('normal','shared')])
    sets = dict(pool=wrist,A=wrist[::2],B=wrist[1::2],**{str(i):[d] for i,d in enumerate(wrist)})
    stats = {k:{name:score(sum((s[:n] for s in sets[k]),[])) for name,n in [('early',12),('all',None)]}
             for k in sets}
    return dict(cpu=process_time()-start,launches=ids,updates=models['all'].n,latency_ns=latency,
        table=estimates,groups=groups,drops=wrist,stats=stats,**compare(groups,stats),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    print(d['passed'],d['transferred'],d['frozen_pass'],d['cpu'],d['latency_ns'])
    for k,g in d['groups'].items():
        print(k,[(j,round(x['position'],4),round(x['velocity'],4)) for j,x in g.items()])
    for k,g in d['stats'].items():
        print(k,[(j,round(1000*x['position'],3),round(1000*g['all'][j]['position'],3)) for j,x in g['early'].items()])
