"""CL331. Can remaining joint motion preserve the blade's task velocity?"""
from pathlib import Path
from time import process_time
import numpy as np
from . import game_contrast as source
from .game_contrast import game,policy,motor,_read,_write,digest

ROOT = Path('artifacts/cl331_free_joints')
RADIUS = .076
DAMPING = .025


def distribute(jac,raw,lo,hi):
    current = np.clip(raw,lo,hi)
    free = current==raw
    if free.all():
        return current
    for _ in range(len(raw)):
        if not free.any():
            break
        j = jac[:,free]
        residual = jac@(raw-current)
        step = np.linalg.solve(j.T@j+DAMPING**2*np.eye(j.shape[1]),j.T@residual)
        proposed = current.copy()
        proposed[free] += step
        clipped = np.clip(proposed,lo,hi)
        if np.array_equal(proposed,clipped):
            current = proposed
            break
        i = np.argmax(np.abs(proposed-clipped))
        current[i] = clipped[i]
        free[i] = False
    return current


def evaluate(arm,limits,q,ref,aim,v,remaining):
    stride,low,high = limits[:,:5]
    h = remaining-2.
    requested = v+(aim-ref-h*v)*(2./max(2.,h+1.))
    sent = np.clip(requested/stride,-.8,.8)
    lo,hi = np.maximum(low-ref,-.8*stride),np.minimum(high-ref,.8*stride)
    vanilla = np.clip(requested,lo,hi)
    n = arm.pose(q)[0,3:]
    jac = arm.tangent(q)
    task = np.vstack([n@jac[:3],RADIUS*jac[3:]])
    revised = distribute(task,requested,lo,hi)
    assert np.all(revised>=lo) and np.all(revised<=hi)
    if np.array_equal(vanilla,requested):
        np.testing.assert_array_equal(vanilla,revised)
    displacement = jac[:3]@(revised-vanilla)
    norm = np.linalg.norm
    return sent,[norm(task@(requested-x)) for x in (vanilla,revised)]+[
        norm(displacement-n*(displacement@n)),float(norm(revised-vanilla)>1.e-10)]


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    arm,actor = body.Arm(),motor.Motor(False)
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,motor.BANK}
    files.update(Path(o.__file__) for o in (body,source,game,policy,policy.servo,motor,motor.path))
    rows = []
    for slot in range(4):
        original = game.ROOT/f'live-{slot//2}.json.gz'
        paired = source.ROOT/f'case-{slot}.json.gz'
        files.update((original,paired))
        data,match = _read(original),_read(paired)
        for d in (data,match):
            assert all(digest(k)==v for k,v in d['pins'].items())
        games = data['games'][slot%2::2]
        entries = [(g['points'][0],r) for g in games for r in g['requests']]
        for (p,r),a in zip(entries,match['rows'],strict=True):
            t = a['trials'][0]
            assert r==a['request'] and p['card']['id']==a['launch'] and t['role']=='actual'
            f,d = policy.table.forecast(actor,t['h'])
            theta = np.array(r['estimate'])
            aim,v,clock = policy.request(actor,arm,t['h'],f,f+d@theta,theta,'empirical',r['sign'])
            assert clock==r['clock']
            ticks = []
            for i in range(int(np.ceil(clock))):
                j = r['tick']+i
                _,_,q,ref = p['obs'][j]
                sent,metrics = evaluate(arm,actor.limits,np.array(q),np.array(ref),aim,v,clock-i)
                np.testing.assert_array_equal(sent,t['u'][i])
                np.testing.assert_array_equal(sent,p['actions'][j][:5])
                ticks.append(metrics)
            old,new,drift,count = np.sum(ticks,axis=0)
            rows.append(dict(launch=a['launch'],leg=a['leg'],hit=t['hit'],won=bool(t['side']),
                lost_mm=1000*old,remaining_mm=1000*new,reduction=1.-new/old if old>0 else 0.,
                tangent_mm=1000*drift,changed=int(count),ticks=ticks))
    misses = [r for r in rows if not r['hit'] and r['leg']]
    assert len(rows)==17 and len(misses)==4
    ok = all(r['changed']>0 for r in misses) and sum(r['reduction']>=.30 for r in misses)>=3
    return dict(cpu=process_time()-start,passed=bool(ok),rows=rows,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['passed'])
    for v in r['rows']:
        print(v['launch'],v['leg'],int(v['hit']),int(v['won']),v['changed'],
              np.round([v['lost_mm'],v['remaining_mm'],v['reduction'],v['tangent_mm']],2))
