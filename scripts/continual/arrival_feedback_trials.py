"""CL308. No teacher prefix or future commands in the per-cycle controller."""
from pathlib import Path
import sys
from time import process_time,perf_counter_ns
import numpy as np
from . import student_capture as cap, arrival_feedback as servo
from .student_capture import base,drop,job,tool,digest,_read,_write,flight,goals

ROOT = Path('artifacts/cl308_arrival_feedback')


def task(arm,player,h,offset):
    path = base.motor.path
    f = player.observer.predict(*base.motor.cam.features(h['x']))
    bank = player.params
    j,pose,clock = path.retrieve(bank,f,np.r_[h['q'][:5],h['ref'][:5]],'metric')
    _,incoming,_ = path.project(f,bank['x'][[j],1])
    normal = arm.pose(pose)[0,3:]
    normal *= np.sign(normal[1])
    position = flight.initial(player,h)
    aims = {}
    for sign in (-1,1):
        v = goals.goal(position,sign,'gravity')-incoming[0]
        v /= np.linalg.norm(v)
        delta = bank['readout'][j,:,3:]@(v-normal*(normal@v))
        aim = pose+np.clip(delta[:5],-1.5*path.SCALES[:5],1.5*path.SCALES[:5])
        aim[4] -= offset
        aims[sign] = aim
    return aims,bank['rate'][j],float(clock)


def play(execute,s,arm,player,h,offset,source,delay):
    begin = perf_counter_ns()
    aims,v,clock = task(arm,player,h,offset)
    cue_ns = perf_counter_ns()-begin
    count = min(46,int(np.ceil(clock+2)))
    stride,lo,hi = player.limits[:,:5]
    u = np.zeros((len(servo.OPTIONS),46,5))
    n = len(u)-2
    references = np.tile(h['ref'][:5],(n,1))
    motors = [servo.Servo(k,player.limits) for k,_ in servo.OPTIONS[:n]]
    records = [[] for _ in servo.OPTIONS]
    times = [[] for _ in servo.OPTIONS]
    np.testing.assert_array_equal(h['q'],s['q'])
    np.testing.assert_allclose(h['ref'],s['ref'],rtol=0,atol=1e-12)
    for tick in range(count):
        if tick==0:
            # Row zero of the native trace is reserved for evaluator diagnostics.
            observed = np.tile(h['q'][:5],(n,1))
        else:
            q,_ = execute(s,base.timing.deliver(u[:n],delay))
            observed = q[:,tick]
        for i,(_,sign) in enumerate(servo.OPTIONS[:n]):
            if not np.isfinite(observed[i]).all():
                continue
            begin = perf_counter_ns()
            rate,lag = motors[i].step(observed[i],references[i],aims[sign],v,clock-tick)
            times[i].append(perf_counter_ns()-begin)
            u[i,tick] = rate
            records[i].append([tick,observed[i].tolist(),lag])
        references = np.clip(references+stride*u[:n,tick],lo,hi)
    teacher = [t for t in source['trials'] if t['key']=='late_gravity']
    u[n:] = np.stack([t['u'] for t in teacher])
    assert np.max(abs(u))<=.80000001
    sent = base.timing.deliver(u,delay)
    q,out = execute(s,sent)
    q2,z = execute(s,sent)
    np.testing.assert_array_equal(q,q2)
    for k in ('legal','landing','approach'):
        np.testing.assert_array_equal(out[k],z[k])
    sides = tool.half_table.outcome(out['legal'].astype(bool),out['landing'])
    if not delay:
        np.testing.assert_array_equal(sides[n:],[t['sides'][0] for t in teacher])
    trials = []
    for i,(k,sign) in enumerate(servo.OPTIONS):
        for tick,obs,_ in records[i]:
            if tick:
                np.testing.assert_array_equal(q[i,tick],obs)
        trials.append(dict(role=k,sign=sign,side=int(sides[i]),hit=bool(out['approach'][i,18]==1),
                  u=u[i].tolist(),reads=records[i],ns=times[i]))
    return dict(launch=source['launch'],panel=source['panel'],h=h,delay=delay,clock=clock,
                cue_ns=cue_ns,trials=trials)


def run(slot):
    start = process_time()
    path = job.ROOT/f'case-{slot}.json.gz'
    files = {path,ROOT/'PROTOCOL.md',Path(__file__),Path(servo.__file__),Path(cap.__file__)}
    rows = []
    with cap.environment(slot,files) as (arm,player,offset,data,execute):
        for r in _read(path)['rows'][slot::4]:
            s,h = data[r['launch']]
            for lag in (0,2):
                rows.append(play(execute,s,arm,player,h,offset,r,lag))
                print(slot,len(rows),flush=True)
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
