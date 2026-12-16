"""CL315. Recalculate the learned coefficient, requested heights and joint rates."""
from pathlib import Path
import numpy as np
from . import drop_velocity_trials as job
from .drop_velocity_trials import ROOT,skill,prior,optical,digest,_read,_write


def measure(r):
    trial = r['trial']
    b = next((e for e in trial['events'] if e['kind']=='bounce' and e['index']==1),None)
    result = dict(role=r['role'],goal=r['rise'],seed=trial['seed'],profile=r['profile'])
    if b is None:
        return dict(**result,error=.30,height=None,drift=None)
    a = next(e for e in trial['events'] if e['kind']=='contact')
    return dict(**result,error=abs(b['rise']-r['rise']),height=b['rise'],
                drift=float(np.linalg.norm(np.subtract(a['ball'][:2],b['ball'][:2]))))


def summary(rows):
    out = {}
    for role in skill.ROLES:
        cohort = [r for r in rows if r['role']==role]
        pairs = 0
        for seed in {r['seed'] for r in cohort}:
            low,high = [r['height'] for r in cohort if r['seed']==seed]
            pairs += int(low is not None and high is not None and high-low>=.04)
        def mean(values):
            return float(np.mean(values)) if values else None
        heights = [mean([r['height'] for r in cohort if r['goal']==g and r['height'] is not None])
                   for g in skill.RISES]
        out[role] = dict(legal=sum(r['height'] is not None for r in cohort),pairs=pairs,
                    error=mean([r['error'] for r in cohort]),heights=heights,
                    drift=mean([r['drift'] for r in cohort if r['drift'] is not None]))
    return out


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(job.__file__)}
    arm = body.Arm()
    with np.load(optical.DATA) as z:
        factor,n = skill.learn(z)
    measured,ns,deadlines = [],[],[]
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        cpu += d['cpu']
        assert all(digest(k)==v for k,v in d['pins'].items())
        offset = prior.learn(arm,slot)[0]['all']
        assert (d['offset'],d['factor'],d['n'])==(offset,factor,n)
        expected = [(p,k,g) for p in range(2) for k in skill.ROLES for g in skill.RISES]
        for r,(p,k,g) in zip(d['rows'],expected,strict=True):
            trial = r['trial']
            assert (r['profile'],r['role'],r['rise'])==(p,k,g)
            assert trial['seed']==31815000+2*slot+p and trial['observed']==list(range(skill.SENSE))
            assert r['proof']['blade_gripper_m']>0
            actor = skill.Drop(arm,np.asarray(d['limits']),k,g,factor,offset)
            for obs,u in zip(r['history'],trial['actions'],strict=True):
                x,q,ref,full,motor = obs
                cmd = actor.step(x,np.array(q),np.array(ref))
                np.testing.assert_array_equal(u,np.r_[cmd,0.])
                ns.append([full,motor])
            assert actor.deadline==r['deadline']
            deadlines.append(r['deadline'])
            measured.append(measure(r))
    stats = summary(measured)
    groups = [summary([r for r in measured if r['profile']==i]) for i in (0,1)]
    a = stats['learned']
    control = a['pairs']>=6 and a['error']<min(stats[k]['error'] for k in ('zero','reverse'))
    learned = a['error']<=.90*stats['constant']['error'] and all(
        d['learned']['error']<d['constant']['error'] for d in groups)
    valid = [v for v in deadlines if v is not None]
    t = np.asarray(ns)/1e6
    return dict(stats=stats,groups=groups,rows=measured,cpu=cpu,control=control,learning=learned,
        factor=factor,n=n,readable=len(valid),median=float(np.median(valid)) if valid else None,
        times=dict(n=len(ns),p99=np.percentile(t,99,axis=0).tolist(),late=(t>1000/60).sum(axis=0).tolist()),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['control'],r['learning'],r['factor'],r['n'],r['readable'],r['median'],r['times'])
    for k,v in r['stats'].items():
        print(k,*v.values(),[g[k]['error'] for g in r['groups']])
