"""CL316. Rebuild each requested rate and grade the first visible flights."""
from pathlib import Path
import numpy as np
from . import visible_returns_trials as job
from .visible_returns_trials import ROOT,actor,response,prior,optical,digest,_read,_write


def reissue(arm,r,factor,offset):
    t = r['trial']
    player = actor.Player(arm,np.asarray(r['limits']),r['role'],factor,offset)
    assert r['proof']['blade_gripper_m']>0
    assert t['observed']==list(range(t['ticks']))
    times = []
    first = None
    for i,(h,u) in enumerate(zip(r['history'],t['actions'],strict=True)):
        x,q,ref,d,count,total,policy = h
        rate = player.step(x,np.asarray(q),np.asarray(ref))
        assert player.deadline==d and player.writes==count
        np.testing.assert_array_equal(u,np.r_[rate,0.])
        if count and first is None:
            first = i
        times.append([total,policy])
    paid = [e for e in t['events'] if e['kind']=='bounce']
    contacts = [e for e in t['events'] if e['kind']=='contact']
    assert t['score']==len(paid)
    travel = [float(np.linalg.norm(np.subtract(e['ball'][:2],contacts[e['index']-1]['ball'][:2]))) for e in paid]
    return dict(seed=t['seed'],view=t['view'],role=r['role'],score=t['score'],ticks=t['ticks'],
            reason=t['reason'],contacts=len(contacts),seen=sum(h[0] is not None for h in r['history']),
            updates=player.writes,first=first,drift=travel,rise=[e['rise'] for e in paid]),times


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(job.__file__)}
    arm = body.Arm()
    with np.load(optical.DATA) as z:
        factor,n = response.learn(z)
    rows,times = [],[]
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        cpu += d['cpu']
        assert all(digest(k)==v for k,v in d['pins'].items())
        offset = prior.learn(arm,slot)[0]['all']
        assert (factor,n,offset)==(d['factor'],d['n'],d['offset'])
        for r,(view,role) in zip(d['rows'],[(v,k) for v in actor.VIEWS for k in actor.ROLES],strict=True):
            result,cost = reissue(arm,r,factor,offset)
            assert (result['seed'],result['view'],result['role'])==(31816000+slot,view,role)
            rows.append(result)
            times.extend(cost)
    stats = {}
    for v in actor.VIEWS:
        a,b = [np.array([r['score'] for r in rows if r['view']==v and r['role']==k]) for k in actor.ROLES]
        advance = np.median(a)>=4 and sum(a-b)>=4 and all(sum((a-b)[p::2])>0 for p in (0,1))
        stats[v] = dict(active=a.tolist(),level=b.tolist(),median=float(np.median(a)),advance=bool(advance))
    cost = np.array(times)/1.e6
    return dict(stats=stats,rows=rows,cpu=cpu,timing=dict(n=len(cost),p99=np.percentile(cost,99,axis=0).tolist(),
            late=(cost>1000/60).sum(axis=0).tolist()),pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['stats'],r['timing'])
    for v in r['rows']:
        print(*list(v.values())[:10],np.round(v['drift'],3),np.round(v['rise'],3))
