"""CL393. Independently reconstruct issued commands and report disqualified trials."""
from pathlib import Path
import numpy as np
from . import probe_drop as job
from .probe_drop import ROOT,ROLES,_read,_write,digest


def reissue(arm,r,factor,estimate,truth):
    t = r['trial']
    player = job.Player(arm,np.array(r['limits']),factor,estimate)
    assert t['observed']==list(range(t['ticks'])) and t['view']=='wrist'
    times = []
    for record,applied in zip(r['history'],t['actions'],strict=True):
        x,q,sent,total,policy = record
        u = player.step(x,np.array(q))
        np.testing.assert_array_equal(sent,u)
        np.testing.assert_array_equal(np.r_[np.clip(truth@u,-.8,.8),0.],applied)
        times.append((total,policy))
    proof = r['proof']
    assert proof['blade_gripper_m']>0
    invalid = proof.get('invalid')
    assert bool(invalid)==(proof['nearest'][2]<=0)
    contacts = [e for e in t['events'] if e['kind']=='contact']
    paid = [e for e in t['events'] if e['kind']=='bounce']
    assert len(paid)==t['score']
    if not invalid:
        assert proof['verified']==[[e['index'],e['time']] for e in paid]
    drift = [float(np.linalg.norm(np.subtract(e['ball'][:2],contacts[e['index']-1]['ball'][:2]))) for e in paid]
    return dict(seed=t['seed'],invalid=invalid,nearest=proof['nearest'],flights=t['score'] if not invalid else 0,
            raw=t['score'],ticks=t['ticks'],reason=t['reason'],contacts=len(contacts),drift=drift,
            first=drift[0] if drift and not invalid else .20,rise=[e['rise'] for e in paid]),times


def summarize(rows):
    def stats(k):
        x = [r[k] for r in rows]
        return dict(flights=sum(v['flights'] for v in x),full=sum(v['ticks']==120 and not v['invalid'] for v in x),
                 invalid=sum(bool(v['invalid']) for v in x),drift=float(np.median([v['first'] for v in x])),
                 rise=float(np.median([v['rise'][0] for v in x if v['rise'] and not v['invalid']])) if any(
                       v['rise'] and not v['invalid'] for v in x) else None)
    results = {k:stats(k) for k in ROLES}
    gains = [sum(v['carry']['flights']-v['empty']['flights'] for v in rows[i:i+4]) for i in (0,4)]
    better = sum(r['carry']['first']<r['empty']['first'] for r in rows)
    clean = not any(results[k]['invalid'] for k in ('carry','empty','short'))
    passed = clean and better>=6 and min(gains)>0 and results['carry']['flights']>results['short']['flights']
    return dict(stats=results,by_sign=gains,better=better,passed=passed)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(job.__file__)}
    arm = body.Arm()
    rows,timing = [],[]
    with np.load(job.optical.DATA) as z:
        factor,n = job.response.learn(z)
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        d = _read(path)
        cpu += d['cpu']
        files.add(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        assert (slot,factor,n,job.PROFILES[slot%2])==(d['slot'],d['factor'],d['n'],d['settings'])
        estimates = job.maps(slot//2,files)
        for j,group in enumerate(d['rows']):
            values = {}
            for role in ROLES:
                v,t = reissue(arm,group[role],factor,estimates[role],estimates['exact'])
                assert v['seed']==31893000+2*slot+j
                assert group[role]['history'][0][:2]==group['empty']['history'][0][:2]
                v['change'] = next((i for i,(u,b) in enumerate(zip(group[role]['history'],group['empty']['history']))
                           if u[2]!=b[2]),None)
                values[role] = v
                timing.extend(t)
            rows.append(values)
    assert len(rows)==8
    t = np.asarray(timing)/1.e6
    return dict(rows=rows,**summarize(rows),cpu=cpu,timing=dict(n=len(t),p99=np.percentile(t,99,axis=0).tolist(),
         late=(t>1000/60).sum(0).tolist()),pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['stats'],d['by_sign'],d['better'],d['passed'],d['cpu'],d['timing'])
    for r in d['rows']:
        print(r['carry']['seed'],[(k,r[k]['flights'],round(r[k]['first'],4),r[k]['change']) for k in ROLES])
        for k,v in r.items():
            if v['invalid']:
                print(k,v['invalid'],v['nearest'],v['raw'])
