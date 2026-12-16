"""CL377. Separate reachable reference from acquired joint motion."""
from pathlib import Path
import numpy as np
from . import shared_preparation as job
from .shared_preparation import ROOT,ROLES,old,paths,phase,digest,_write


def validate(u,p,r):
    j = r['leg']
    events = [e for e in p['events'] if e['step']<=u['start']]+u['events']
    for k,label,m in [('contact','hit',j),('legal_return','paid',j+1)]:
        assert old.event(events,k,1,m)==u[label]
    assert u['same']==all(old.event(events,k,-1,j)==old.event(p['events'],k,-1,j)
                          for k in ('contact','legal_return'))
    assert u['paid'] or any(e['kind']=='point' and e['step']==events[-1]['step'] for e in events)
    assert np.max(abs(np.array(u['actions'])[:,:5]))<=.8


def errors(u,ref):
    def state(trial,t):
        return next((np.array(v['q']) for v in trial['track'] if v['t']==t),None)
    t = round(u['at'])-1
    a,b,c,d = state(u,t-1),state(u,t),state(ref,t-1),state(ref,t)
    if any(v is None for v in (a,b,c,d)):
        return {}
    return dict(gap=u['gap'],position=(b-d).tolist(),rate=(b-a-d+c).tolist())


def summary(group):
    def metrics(rows):
        valid = [r for r in rows if r['error']]
        return dict(n=len(rows),same=sum(r['same'] for r in rows),hit=sum(r['hit'] for r in rows),
                    clean=sum(r['clean'] for r in rows),blocked=sum(r['blocked'] for r in rows),
                    stable=sum(bool(r['stable']) for r in rows) if rows and rows[0]['rescue'] else None,
                    measured=len(valid),exact=sum(max(map(abs,r['error']['gap']))<1.e-7 for r in valid),
                    medians={k:float(np.median([max(map(abs,r['error'][k])) for r in valid]))
                             for k in ('gap','position','rate')} if valid else {})
    return {k:metrics([r for r in group if r['rescue']==v]) for k,v in [('prior',False),('rescue',True)]}


def report():
    files = {Path(__file__)}
    samples = list(job.cases(files))
    teachers = {}
    for i in range(4):
        for row in paths.load(files,phase.ROOT/f'case-{i}.json.gz')['rows']:
            teachers[row['player'],row['launch'],row['leg']] = row['trials']['both']
    cpu = 0.
    groups = {k:[] for k in ROLES[1:]}
    for i in range(4):
        d = paths.load(files,ROOT/f'case-{i}.json.gz')
        cpu += d['cpu']
        for row,(r,p,start) in zip(d['rows'],samples[i::4],strict=True):
            key = (r['player'],r['launch'],r['leg'])
            assert tuple(row[k] for k in ('player','launch','leg'))==key
            original = row['trials']['original']
            validate(original,p,r)
            assert bool(original['paid'])==r['legal']
            assert original['actions']==p['actions'][r['cue']:r['cue']+len(original['actions'])]
            for k in groups:
                u = row['trials'][k]
                assert u['first']==r['first'] and u['start']==start
                np.testing.assert_array_equal(u['target'],r['target'])
                assert len(u['stress'])==2*(not r['legal'] and phase.clean(u))
                for v in [u,*u['stress']]:
                    validate(v,p,r)
                    if k=='normal':
                        assert v['actions'][:r['first']-start]==p['actions'][start:r['first']]
                groups[k].append(dict(key=list(key),rescue=not r['legal'],hit=bool(u['hit']),
                    same=u['same'],blocked=bool(u['blocked']),clean=phase.clean(u),
                    stable=bool(u['stress']) and all(map(phase.clean,u['stress'])) if not r['legal'] else None,
                    reason=None if u['paid'] else next(e['reason'] for e in u['events'] if e['kind']=='point'),
                    error=errors(u,original if r['legal'] else teachers[key])))
    scores = {k:summary(g) for k,g in groups.items()}
    s = scores['shared']
    assert s['prior']['n']==s['rescue']['n']==6
    passed = (s['rescue']['stable']>=3 and s['rescue']['stable']>scores['normal']['rescue']['stable']
            and s['prior']['clean']==6 and not s['rescue']['blocked'])
    return dict(cpu=cpu,rows=groups,scores=scores,passed=passed,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['scores'],d['cpu'],d['passed'])
