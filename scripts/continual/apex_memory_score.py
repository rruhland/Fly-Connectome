"""CL317. Reissue public updates and compare matched flight indices."""
from pathlib import Path
import numpy as np
from . import apex_memory_trials as job
from .apex_memory_trials import ROOT,actor,response,prior,optical,_read,_write,digest


def score(r):
    goal = actor.base.RISE
    t = r['trial']
    paid = [e for e in t['events'] if e['kind']=='bounce']
    contacts = [e for e in t['events'] if e['kind']=='contact']
    assert len(paid)==t['score']
    heights = {e['index']:e['rise'] for e in paid}
    errors = [abs(heights.get(i,0.)-goal) for i in range(2,9)]
    drift = [float(np.linalg.norm(np.subtract(e['ball'][:2],contacts[e['index']-1]['ball'][:2]))) for e in paid]
    return dict(score=t['score'],ticks=t['ticks'],reason=t['reason'],errors=errors,drift=drift,
            rises=[e['rise'] for e in paid],observations=len(r['feedback']),mean=float(np.mean(errors)))


def audit(r,arm,factor,offset):
    t = r['trial']
    a = actor.Player(arm,np.asarray(r['limits']),r['role'],factor,offset)
    assert t['observed']==list(range(t['ticks'])) and r['proof']['blade_gripper_m']>0
    timings = []
    for h,u in zip(r['history'],t['actions'],strict=True):
        x,q,ref,d,n,total,motor = h
        cmd = a.step(x,np.array(q),np.array(ref))
        np.testing.assert_array_equal(u,np.r_[cmd,0.])
        assert a.deadline==d and a.writes==n
        timings.append([total,motor])
    assert a.feedback.events==r['feedback']
    return timings


def paired(rows):
    main = rows[0]
    for other in rows[1:]:
        first = main['feedback'][0][0] if main['feedback'] else len(main['history'])
        np.testing.assert_array_equal(main['trial']['actions'][:first],other['trial']['actions'][:first])
        def initial(r):
            return next((e for e in r['trial']['events'] if e['kind']=='bounce' and e['index']==1),None)
        assert initial(main)==initial(other)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    files = {Path(__file__),Path(job.__file__)}
    with np.load(optical.DATA) as z:
        factor,n = response.learn(z)
    rows = {k:[] for k in actor.ROLES}
    cpu = 0.
    times = []
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        offset = prior.learn(arm,slot)[0]['all']
        assert (d['factor'],d['n'],d['offset'])==(factor,n,offset)
        paired(d['rows'])
        for k,r in zip(actor.ROLES,d['rows'],strict=True):
            assert r['role']==k and r['trial']['seed']==31817000+slot
            assert all(r['trial']['physics'][field]==value for field,value in job.PROFILES[slot%2].items())
            times.extend(audit(r,arm,factor,offset))
            rows[k].append(score(r))
    stats = {}
    for k,g in rows.items():
        error = np.array([r['mean'] for r in g])
        stats[k] = dict(counts=[r['score'] for r in g],complete=sum(r['reason'] is None for r in g),
             error=float(error.mean()),panels=[float(error[p::2].mean()) for p in range(2)],
             drift=float(np.mean([v for r in g for v in r['drift']])),
             estimates=[r['observations'] for r in g])
    a = stats['online']
    passed = all(a['error']<=margin*stats[k]['error'] and sum(a['counts'])>=sum(stats[k]['counts'])
             and all(x<y for x,y in zip(a['panels'],stats[k]['panels'],strict=True))
             for k,margin in [('first',.90),('frozen',.85)])
    ms = np.asarray(times)/1.e6
    return dict(cpu=cpu,passed=passed,stats=stats,rows=rows,
             timing=dict(n=len(times),p99=np.percentile(ms,99,axis=0).tolist(),late=(ms>1000/60).sum(0).tolist()),
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['passed'],r['timing'])
    for k,v in r['stats'].items():
        print(k,*v.values())
