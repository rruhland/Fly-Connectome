"""CL378. Test changed-action response and first-drop transfer separately."""
from copy import deepcopy
from pathlib import Path
from time import process_time,perf_counter_ns
import numpy as np
from . import recursive_encoders as model,shared_preparation as trial,reversals as logs
from .shared_preparation import paths,digest,_write

ROOT = Path('artifacts/cl378_motion_memory')
BASE = {k:k for k in ('reference','follower','velocity')}


def fit(files,avoid):
    session = model.Memory()
    linear = model.Memory(False)
    snapshots = {}
    launches = []
    elapsed = []
    for g in paths.load(files,logs.play.ROOT/'center'/'live-0.json.gz')['games']:
        i = g['points'][0]['card']['id']
        if i in avoid:
            continue
        launches.append(i)
        for p in g['points']:
            q,ref = np.array([v[2:4] for v in p['obs']]).transpose(1,0,2)
            for t in range(1,len(q)-1):
                args = q[t],q[t]-q[t-1],ref[t],ref[t+1]-ref[t],q[t+1]-q[t]
                start = perf_counter_ns()
                session.step(*args)
                elapsed.append(perf_counter_ns()-start)
                linear.step(*args)
        if len(launches) in (1,4):
            snapshots[str(len(launches))] = deepcopy(session)
    return {**BASE,'linear':linear,**snapshots,'all':session},launches,np.percentile(elapsed,[50,99]).tolist()


def table(files,predictors,samples):
    limits = trial.old.study.game.motor.Motor(False).limits[:,:5]
    estimates = []
    for i in range(4):
        d = paths.load(files,trial.ROOT/f'case-{i}.json.gz')
        for r,(case,p,start) in zip(d['rows'],samples[i::4],strict=True):
            assert all(case[k]==r[k] for k in ('launch','leg','player'))
            q,ref = np.array(p['obs'][start][2:4])
            v = q-p['obs'][start-1][2]
            pair = {}
            for role in ('normal','shared'):
                result = r['trials'][role]
                end = round(result['at'])-1
                u = np.array(result['actions'])[:end-start,:5]
                assert len(u)==end-start and result['start']==start
                seq = [ref]
                for cmd in u:
                    seq.append(np.clip(seq[-1]+limits[0]*cmd,*limits[1:]))
                steps = np.diff(seq,axis=0)
                pred = {k:model.rollout(m,q,v,ref,steps) for k,m in predictors.items()}
                a,b = [np.array(t['q']) for t in result['track'] if t['t'] in (end-1,end)]
                pair[role] = {**pred,'label':np.stack([b,b-a])}
            pair['effect'] = {k:w-pair['normal'][k] for k,w in pair['shared'].items()}
            estimates.append(dict(key=[r['player'],r['launch'],r['leg']],
                pair={role:{k:x.tolist() for k,x in group.items()} for role,group in pair.items()}))
    return estimates


def drop(q,ref,session,linear):
    online,cold = deepcopy(session),model.Memory()
    controls = {**BASE,'linear':linear,'frozen':session,'online':online,'cold':cold}
    data = []
    for t in range(1,len(q)-6):
        if t>=2:
            for m in (online,cold):
                m.step(q[t-1],q[t-1]-q[t-2],ref[t-1],ref[t]-ref[t-1],q[t]-q[t-1])
        steps = np.diff(ref[t:t+7],axis=0)
        predictions = {k:model.rollout(m,q[t],q[t]-q[t-1],ref[t],steps).tolist() for k,m in controls.items()}
        predictions['label'] = [q[t+6].tolist(),(q[t+6]-q[t+5]).tolist()]
        data.append(predictions)
    return data


def score(rows):
    def summary(k):
        err = np.abs(np.stack([np.subtract(x[k],x['label']) for x in rows]))
        return dict(position=float(err[:,0].mean()),velocity=float(err[:,1].mean()),
                    worst=float(err[:,0].max(axis=1).mean()))
    return {k:summary(k) for k in rows[0] if k!='label'}


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(m.__file__) for m in (model,trial,trial.plan,paths,logs,logs.wrist,logs.play,trial.old))
    samples = list(trial.cases(files))
    models,ids,latency = fit(files,{r['launch'] for r,p,t in samples})
    estimates = table(files,models,samples)
    groups = {role:score([r['pair'][role] for r in estimates]) for role in ('normal','shared','effect')}
    groups['pool'] = score([r['pair'][role] for r in estimates for role in ('normal','shared')])
    def ratio(role,key):
        g = groups[role]
        return g['all'][key]/min(g[k][key] for k in (*BASE,'linear'))
    passed = ratio('pool','position')<=.85 and ratio('pool','velocity')<1 and ratio('effect','position')<1
    wrist = []
    for i in range(4):
        d = paths.load(files,logs.wrist.ROOT/f'case-{i}.json.gz')
        case, = [r for r in d['rows'] if r['role']=='online']
        q,ref = np.array([v[1:3] for v in case['history']]).transpose(1,0,2)
        wrist.append(drop(q,ref,models['all'],models['linear']))
    def evaluate(sets):
        return {name:score(sum([s[:n] for s in sets],[])) for name,n in [('early',12),('all',None)]}
    sets = dict(pool=wrist,A=wrist[::2],B=wrist[1::2],**{str(i):[d] for i,d in enumerate(wrist)})
    stats = {k:evaluate(s) for k,s in sets.items()}
    first = stats['pool']['early']
    transferred = first['online']['position']<min(first[k]['position'] for k in (*BASE,'cold','linear'))
    for profile in ('A','B'):
        g = stats[profile]['all']
        transferred &= g['online']['position']<g['cold']['position']
    return dict(cpu=process_time()-start,launches=ids,updates=models['all'].n,latency_ns=latency,
        table=estimates,groups=groups,passed=passed,drops=wrist,stats=stats,transferred=transferred,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    print(d['passed'],d['transferred'],d['cpu'],len(d['launches']),d['updates'],d['latency_ns'])
    for k,g in d['groups'].items():
        print(k,[(j,round(x['position'],4),round(x['velocity'],4)) for j,x in g.items()])
    for k,g in d['stats'].items():
        print(k,[(j,round(1000*x['position'],3),round(1000*g['all'][j]['position'],3)) for j,x in g['early'].items()])
