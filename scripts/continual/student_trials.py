"""CL307. Last ten rates from per-cycle feedback or a matched control."""
from pathlib import Path
from time import process_time,perf_counter_ns
import sys
import numpy as np
from . import student_capture as cap
from .student_capture import ROOT,actor,repeat,tool,digest,_read,_write


def play(execute,s,arm,player,offset,weights,h,r):
    start,prefix,ref,trend,goals = cap.public(player,h,offset)
    assert start==r['start']
    limits = player.limits
    stride,lo,hi = limits[:,:5]
    u = np.zeros((len(actor.OPTIONS),46,5))
    u[:,:start] = prefix
    n = len(actor.OPTIONS)-2
    motors = [actor.Direct(k,arm,limits,trend,offset,goals[sign],weights) for k,sign in actor.OPTIONS[:n]]
    refs = np.tile(ref,(n,1))
    reads = [[] for _ in actor.OPTIONS]
    times = [[] for _ in actor.OPTIONS]
    for tick in range(start,min(46,start+10)):
        # A replayed prefix supplies one new encoder row, never later observations.
        q,_ = execute(s,u[:n])
        for i,motor in enumerate(motors):
            obs = q[i,tick]
            if not np.isfinite(obs).all():
                continue
            reads[i].append([tick,obs.tolist(),refs[i].tolist()])
            begin = perf_counter_ns()
            rate = motor.step(obs,refs[i],start+5-tick)
            times[i].append(perf_counter_ns()-begin)
            u[i,tick] = rate
        refs = np.clip(refs+stride*u[:n,tick],lo,hi)
    # Add teacher only after all student calls.
    teacher = [v for v in r['trials'] if v['key']=='late_gravity']
    u[n:] = np.array([v['u'] for v in teacher])
    np.testing.assert_array_equal(u[n:,:start],np.stack([prefix,prefix]))
    assert np.max(abs(u))<=.80000001
    q,out = execute(s,u)
    sides = tool.half_table.outcome(out['legal'].astype(bool),out['landing'])
    np.testing.assert_array_equal(sides[n:],[v['sides'][0] for v in teacher])
    again,z = execute(s,u)
    np.testing.assert_array_equal(q,again)
    for k in ('approach','legal','landing'):
        np.testing.assert_array_equal(out[k],z[k])
    trials = []
    for i,(k,sign) in enumerate(actor.OPTIONS):
        for tick,obs,_ in reads[i]:
            np.testing.assert_array_equal(q[i,tick],obs)
        ap = out['approach'][i]
        trials.append(dict(role=k,sign=sign,side=int(sides[i]),hit=bool(ap[18]==1),
            tick=float(60*ap[0]) if ap[18]==1 else None,
            u=u[i].tolist(),reads=reads[i],ns=times[i]))
    return dict(panel=r['panel'],launch=r['launch'],start=start,h=h,trials=trials)


def run(slot):
    begin = process_time()
    path = repeat.ROOT/f'case-{slot}.json.gz'
    files = {path,Path(__file__)}
    weights,used,_,_ = cap.model(files)
    rows = []
    with cap.environment(slot,files) as (arm,player,offset,data,execute):
        for r in _read(path)['rows'][slot::4]:
            assert r['launch'] not in used
            s,h = data[r['launch']]
            assert h==r['h']
            rows.append(play(execute,s,arm,player,offset,weights,h,r))
            print(slot,len(rows),flush=True)
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-begin,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
