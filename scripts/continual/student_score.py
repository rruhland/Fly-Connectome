"""CL307. Audit held launch assignment, observations and student decisions."""
from pathlib import Path
import numpy as np
from . import student_capture as cap, student_trials as trials
from .student_capture import ROOT, actor,base,drop,repeat,digest,_read,_write


def summary(rows):
    sides = np.array([[t['side'] for t in r['trials']] for r in rows]).reshape(len(rows),-1,2)
    hits = np.array([[t['hit'] for t in r['trials']] for r in rows]).reshape(sides.shape)
    target = sides==[-1,1]
    legal = sides!=0
    def pair(mask,i):
        return [int(np.sum(mask[:,a]&~mask[:,b])) for a,b in [(0,i),(i,0)]]
    return {k:dict(target=int(target[:,i].sum()),legal=int(legal[:,i].sum()),
                both=int(target[:,i].all(axis=1).sum()),contacts=int(hits[:,i].sum()),
                by_side=target[:,i].sum(axis=0).tolist(),
                target_diff=pair(target,i),legal_diff=pair(legal,i))
            for i,k in enumerate(actor.ROLES)}


def criteria(total,panels):
    t = {k:v['target'] for k,v in total.items()}
    student = t['student']
    advance = (student>=max(t['continue'],t['reverse'])+6 and student>t['geometry']
               and total['student']['legal']>=.8*total['teacher']['legal']
               and student>=.7*t['teacher']
               and all(p['student']['target']>p['reverse']['target'] for p in panels))
    return dict(advance=advance,encoder_gain=student-t['no_encoder'])


def audit(arm,player,offset,weights,r,source):
    start,prefix,ref,trend,goals = cap.public(player,r['h'],offset)
    assert start==r['start']
    for key in ('panel','launch','start','h'):
        assert r[key]==source[key]
    for (k,sign),t in zip(actor.OPTIONS,r['trials'],strict=True):
        assert (k,sign)==(t['role'],t['sign'])
        u = np.asarray(t['u'])
        np.testing.assert_array_equal(u[:start],prefix)
        if k=='teacher':
            v, = [v for v in source['trials'] if v['key']=='late_gravity' and v['sign']==sign]
            assert t['side']==v['sides'][0] and t['hit']==v['hit']
            np.testing.assert_array_equal(v['u'],u)
            continue
        motor = actor.Direct(k,arm,player.limits,trend,offset,goals[sign],weights)
        refs = cap.references(ref,u[start:],player.limits)
        assert len(t['ns'])==len(t['reads'])
        expected = np.zeros_like(u[start:])
        prev = start-1
        for tick,obs,command in t['reads']:
            assert prev<tick<min(start+10,46)
            prev = tick
            np.testing.assert_array_equal(command,refs[tick-start])
            expected[tick-start] = motor.step(np.array(obs),refs[tick-start],start+5-tick)
        np.testing.assert_array_equal(expected,u[start:])


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(trials.__file__)}
    weights,used,n,cpu = cap.model(files)
    arm,player = body.Arm(),base.motor.Motor(False)
    rows = []
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        data = _read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        offset = drop.learn(arm,slot)[0]['all']
        archive = _read(repeat.ROOT/f'case-{slot}.json.gz')['rows'][slot::4]
        for r,source in zip(data['rows'],archive,strict=True):
            audit(arm,player,offset,weights,r,source)
            rows.append(r)
    seen = {r['launch'] for r in rows}
    assert len(seen)==len(rows)==28 and len(used)==12 and not seen&used
    total = summary(rows)
    panels = [summary([r for r in rows if r['panel']==p]) for p in range(3)]
    ns = np.array([v for r in rows for t in r['trials'] if t['role']=='student' for v in t['ns']])
    return dict(stats=total,panels=panels,criteria=criteria(total,panels),cpu=cpu,practice=n,
         latency=dict(calls=len(ns),p99_us=float(np.percentile(ns,99)/1000),
                 max_us=float(ns.max()/1000),late=int(sum(ns>1e9/60))),
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['criteria'],r['cpu'],r['practice'],r['latency'])
    for k,v in r['stats'].items():
        print(k,*v.values(),[p[k]['target'] for p in r['panels']])
