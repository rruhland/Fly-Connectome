"""Reconstruct CL308 decisions, delay readout and paired outcomes."""
from pathlib import Path
import numpy as np
from . import arrival_feedback_trials as work
from .arrival_feedback_trials import ROOT,servo,job,base,drop,cap,digest,_read,_write


def summary(rows):
    sides = np.array([[t['side'] for t in r['trials']] for r in rows]).reshape(len(rows),-1,2)
    hits = np.array([[t['hit'] for t in r['trials']] for r in rows]).reshape(sides.shape)
    right = sides==[-1,1]
    def pair(mask,i):
        return [int(np.sum(mask[:,a]&~mask[:,b])) for a,b in [(0,i),(i,0)]]
    return {k:dict(target=int(right[:,i].sum()),legal=int((sides[:,i]!=0).sum()),
                both=int(right[:,i].all(axis=1).sum()),contacts=int(hits[:,i].sum()),
                by_side=right[:,i].sum(axis=0).tolist(),
                target_diff=pair(right,i),legal_diff=pair(sides!=0,i))
            for i,k in enumerate(servo.ROLES)}


def audit(arm,player,offset,r,source):
    h = r['h']
    aims,v,clock = work.task(arm,player,h,offset)
    assert clock==r['clock'] and r['launch']==source['launch'] and r['panel']==source['panel']
    estimates = []
    for (k,sign),t in zip(servo.OPTIONS,r['trials'],strict=True):
        assert (k,sign)==(t['role'],t['sign'])
        u = np.array(t['u'])
        if k=='teacher':
            w, = [v for v in source['trials'] if v['sign']==sign and v['key']=='late_gravity']
            np.testing.assert_array_equal(u,w['u'])
            if not r['delay']:
                assert t['side']==w['sides'][0]
            continue
        motor = servo.Servo(k,player.limits)
        refs = cap.references(h['ref'],u,player.limits)
        assert len(t['ns'])==len(t['reads'])
        expected = np.zeros_like(u)
        prev = -1
        for tick,obs,lag in t['reads']:
            assert prev<tick<min(46,int(np.ceil(clock+2)))
            prev = tick
            if tick==0:
                np.testing.assert_array_equal(obs,h['q'][:5])
            expected[tick],estimate = motor.step(np.array(obs),refs[tick],aims[sign],v,clock-tick)
            assert estimate==lag
            if k=='online' and 6<=tick<=12:
                estimates.append(lag)
        np.testing.assert_array_equal(u,expected)
    assert len(estimates)==14
    return float(np.mean(estimates))


def gates(nom,late,increased):
    t = nom['teacher']
    keep = [k for k in ('online','fixed') if nom[k]['target']>=.75*t['target']
            and nom[k]['legal']>=.75*t['legal'] and nom[k]['target']>=nom['zero_speed']['target']+3]
    adapt = (late['online']['target']>=late['fixed']['target']+4 and
             nom['online']['target']>=nom['fixed']['target']-2 and increased>=9)
    return dict(keep=keep,adapt=adapt)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(work.__file__)}
    arm,player = body.Arm(),base.motor.Motor(False)
    cpu = 0.
    rows,est = [],[]
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        data = _read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        offset = drop.learn(arm,slot)[0]['all']
        archive = _read(job.ROOT/f'case-{slot}.json.gz')['rows'][slot::4]
        assert len(data['rows'])==2*len(archive)
        for i,r in enumerate(data['rows']):
            assert r['delay']==2*(i%2)
            est.append(audit(arm,player,offset,r,archive[i//2]))
            rows.append(r)
    assert len(rows)==2*len({r['launch'] for r in rows})
    stats = [summary(rows[i::2]) for i in (0,1)]
    lag = np.array(est).reshape(-1,2)
    increased = int((lag[:,1]>lag[:,0]).sum())
    def timing(ns):
        return dict(n=len(ns),p99_us=float(np.percentile(ns,99)/1000),
                    max_us=float(max(ns)/1000),late=int(np.sum(np.array(ns)>1e9/60)))
    calls = [ns for r in rows for t in r['trials'] if t['role']=='online' for ns in t['ns']]
    return dict(stats=stats,lag=lag.tolist(),mean=lag.mean(axis=0).tolist(),increased=increased,cpu=cpu,
         criteria=gates(*stats,increased),cue=timing([r['cue_ns'] for r in rows]),latency=timing(calls),
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    for key in ('cpu','criteria','mean','increased','cue','latency'):
        print(key,r[key])
    for p in r['stats']:
        for k,v in p.items():
            print(k,*v.values())
