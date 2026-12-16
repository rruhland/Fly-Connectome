"""CL375. Compare reference phase, actual speed, and useful native exits."""
from pathlib import Path
import numpy as np
from . import drive_phase as test
from .drive_phase import paths,old,ROOT,ROLES,digest,_write,flight_goals


def measure(arm,f,u):
    if not u['hit']:
        return {}
    sep = next(e for e in u['events'] if e.get('collider')=='learner_racket')
    goal = flight_goals.goal(np.array(sep['ball']),f['side'],'gravity')
    residual = np.subtract(sep['velocity'],goal)
    k = u['hit']['step']
    a,b = [t for t in u['track'] if t['t'] in (k-1,k)]
    p,q = arm.pose(np.array([a['q'],b['q']]))
    normal = arm.pose(np.array(f['q']))[0,3:]*f['face']
    speed = 60*(q[:3]-p[:3])@normal
    turn = np.arccos(np.clip(f['face']*p[3:]@normal,-1.,1.))
    return dict(speed=float(speed),need=u['need'],turn=float(turn),
        timing=u['hit']['time']*60-u['at'],forward=float(residual[1]),vertical=float(residual[2]),
        error=float(np.linalg.norm(residual)))


def compare(group):
    clean = [v['clean'] for v in group]
    original = [v['original'] for v in group]
    saved = sum(a and not b for a,b in zip(clean,original))
    lost = sum(b and not a for a,b in zip(clean,original))
    stable_saved = sum(v['stable'] and not v['original'] for v in group)
    metrics = [v['motion'] for v in group if v['hit']]
    return dict(n=len(group),**{k:sum(v[k] for v in group)
            for k in ('hit','same','blocked','legal','clean','stable','original')},
            saved=saved,lost=lost,stable_saved=stable_saved,passed=stable_saved>=2 and saved>lost,
            medians={k:float(np.median([v[k] for v in metrics])) for k in metrics[0]} if metrics else {})


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    files = {Path(__file__),Path(body.__file__),body.MODEL}
    inputs = {(r['player'],r['launch'],r['leg']):(r,p,t) for r,p,t in old.cases(files)}
    cpu = 0.
    groups = {k:[] for k in ROLES}
    for i in range(4):
        d = paths.load(files,ROOT/f'case-{i}.json.gz')
        cpu += d['cpu']
        ref = paths.load(files,old.ROOT/f'case-{i}.json.gz')
        for row,prior in zip(d['rows'],ref['rows'],strict=True):
            j = row['leg']
            key = (row['player'],row['launch'],j)
            r,p,t = inputs.pop(key)
            baseline = prior['trials']['early']
            assert all(row['trials']['early'][k]==v for k,v in baseline.items())
            for role,u in row['trials'].items():
                assert len(u['stress'])==2*test.clean(u)
                for v in [u,*u['stress']]:
                    assert v['start']==t and np.max(abs(np.asarray(v['actions'])))<=.8
                    events = [e for e in p['events'] if e['step']<=t]+v['events']
                    assert old.event(events,'contact',1,j)==v['hit']
                    assert old.event(events,'legal_return',1,j+1)==v['paid']
                    assert v['same']==all(old.event(events,k,-1,j)==old.event(p['events'],k,-1,j)
                                           for k in ('contact','legal_return'))
                    assert v['paid'] or any(e['kind']=='point' and e['step']==events[-1]['step'] for e in events)
                groups[role].append(dict(key=list(key),original=r['legal'],hit=bool(u['hit']),same=u['same'],
                    legal=bool(u['paid']),blocked=bool(u['blocked']),clean=test.clean(u),
                    stable=test.clean(u) and all(map(test.clean,u['stress'])),motion=measure(arm,r['fits']['free'],u)))
    assert not inputs
    scores = {k:compare(g) for k,g in groups.items()}
    return dict(cpu=cpu,rows=groups,scores=scores,passed=any(s['passed'] for s in scores.values()),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for name,row in d['scores'].items():
        print(name,row)
    print(d['cpu'])
