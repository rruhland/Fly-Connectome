"""CL333. Reconstruct the learned maps and all wrist-only decisions."""
from pathlib import Path
import numpy as np
from . import wrist_coordination as study
from .wrist_coordination import ROOT,ROLES,job,digest,_read
from .apex_memory_trials import _write


def score(t):
    contacts = [e for e in t['events'] if e['kind']=='contact']
    paid = [e for e in t['events'] if e['kind']=='bounce']
    assert len(paid)==t['score']
    heights = {e['index']:e['rise'] for e in paid}
    error = [abs(heights.get(i,0.)-study.wrist.RISE) for i in range(1,5)]
    drift = [float(np.linalg.norm(np.subtract(e['ball'][:2],contacts[e['index']-1]['ball'][:2]))) for e in paid]
    return dict(ticks=t['ticks'],score=t['score'],reason=t['reason'],first=error[0],mean=float(np.mean(error)),
                rises=[e['rise'] for e in paid],drift=drift)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    bank = [study.maps(arm,i) for i in range(2)]
    files = {Path(__file__)}
    with np.load(job.optical.DATA) as z:
        factor,n = job.response.learn(z)
    rows = {k:[] for k in ROLES}
    times = []
    cpu = 0.
    for slot in range(4):
        src = ROOT/f'case-{slot}.json.gz'
        files.add(src)
        d = _read(src)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        offset = job.prior.learn(arm,slot)[0]['all']
        assert (d['factor'],d['n'],d['offset'])==(factor,n,offset)
        maps = bank[slot//2]
        for role,r in zip(ROLES,d['rows'],strict=True):
            np.testing.assert_array_equal(d['maps'][role],maps[role])
            t = r['trial']
            assert r['role']==role and t['seed']==33300000+slot and t['view']=='wrist'
            assert all(t['physics'][k]==v for k,v in study.PROFILES[slot%2].items())
            assert t['observed']==list(range(t['ticks'])) and r['proof']['blade_gripper_m']>0
            assert r['history'][0][:2]==d['rows'][0]['history'][0][:2]
            player = study.Player(arm,np.array(r['limits']),maps[role],factor,offset)
            for (x,q,sent,total,motor),u in zip(r['history'],t['actions'],strict=True):
                command = player.step(x,np.asarray(q))
                np.testing.assert_array_equal(sent,command)
                assert abs(command).max()<=.8
                np.testing.assert_array_equal(u,np.r_[np.clip(maps['supplied']@command,-.8,.8),0.])
                times.append([total,motor])
            rows[role].append(score(t))
    stats = {}
    for k,g in rows.items():
        errors = np.array([r['mean'] for r in g])
        stats[k] = dict(counts=[r['score'] for r in g],flights=sum(r['score'] for r in g),
            first=float(np.mean([r['first'] for r in g])),mean=float(errors.mean()),
            drift=float(np.mean([x for r in g for x in r['drift']])),
            panels=errors.reshape(2,2).mean(1).tolist())
    a,b = stats['carry'],stats['identity']
    passed = (a['mean']<=.8*min(b['mean'],stats['opposite']['mean'])
              and all(x<y for x,y in zip(a['panels'],b['panels'],strict=True))
              and a['first']<=b['first'] and a['flights']>=b['flights'])
    cost = np.array(times)/1.e6
    timing = dict(n=len(cost),p99=np.percentile(cost,99,axis=0).tolist(),late=(cost>1000/60).sum(axis=0).tolist())
    return dict(cpu=cpu,passed=passed,stats=stats,rows=rows,timing=timing,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['passed'],d['cpu'],d['timing'])
    for k,v in d['stats'].items():
        print(k,v)
