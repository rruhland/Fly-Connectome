"""CL652. Retrieve time and speed labels from stereo fragments on the table."""
from functools import lru_cache
from pathlib import Path
from time import process_time
import numpy as np
from . import unfiltered_field as raw, early_pair as optics, issued_action as bus
from .early_pair import worker,digest

ROOT = Path('artifacts/cl652_crossing_memory')
SCALE = np.array([.05,.35])
MODES = ('memory','shuffled','constant','ballistic')


def fragments(positions):
    recent = []
    for t,_,_,z in positions:
        if not np.isfinite(z) or not t or (recent and (abs(t-recent[-1][0]-1/30)>1.e-6 or z>=recent[-1][1])):
            recent = []
        if not np.isfinite(z):
            continue
        for j in range(max(2,len(recent)-12),len(recent)):
            depth = recent[j][1]-z
            if depth<=.4:
                yield (depth,15*(recent[j-2][1]-recent[j][1]),t-recent[j][0],30*(recent[-1][1]-z))
        recent.append((t,z))


@lru_cache(1)
def examples():
    a = np.array(list(fragments(raw.positions(raw.SOURCE))))
    y = a[:,2:]
    return a[:,:2],y,np.random.default_rng(652).permutation(y)


def predict(depth,speed):
    if not (depth>0 and speed>0):
        raise ValueError('Expected a descending observation and lower plane')
    x,y,bad = examples()
    d = (x-[depth,speed])/SCALE
    d2 = (d*d).sum(1)
    i = np.argpartition(d2,63)[:64]
    w = np.exp(-.5*d2[i]/max(.01,d2[i].max()*.5))
    w /= w.sum()
    a = np.column_stack((np.ones(len(i)),d[i]))
    coefficient = (w[:,None]*a)@np.linalg.solve(a.T@(w[:,None]*a)+np.diag([0.,.001,.001]),[1.,0.,0.])
    return coefficient@y[i],coefficient@bad[i]


def comparisons(h,s):
    v = s+9.81/30
    terminal = np.sqrt(v*v+19.62*h)
    return np.array([*predict(h,s),(h/s,s),(2*h/(v+terminal),terminal)])


def observation(history,plane):
    points = []
    for j,(x,*_) in enumerate(history):
        if x is not None:
            points.append((j-4,np.array(x[:3])))
        if len(points)==3:
            (a,p),(b,q),(c,r) = points
            assert b-a==c-b==2 and p[2]>q[2]>r[2]>plane
            return c,comparisons(r[2]-plane,15*(p[2]-r[2]))
    raise ValueError('Observation window absent')


def report():
    from scripts.experimental import tt1065_rotary_transfer as arm
    start = process_time()
    files = {Path(__file__),Path(raw.__file__),raw.SOURCE,raw.HELD,Path(bus.pulses.sensor.__file__),
             ROOT/'PROTOCOL.md',Path(arm.__file__),arm.MODEL,optics.ROOT/'results.json'}
    held = np.array(list(fragments(raw.positions(raw.HELD))))
    error = np.abs(np.array([comparisons(h,s) for h,s in held[:,:2]])-held[:,None,2:])
    mae = error.mean(axis=0)
    print('train',len(examples()[0]),'held',len(held),mae)
    rows,means = [],[]
    for schedule in ('normal','missing'):
        errors = []
        for i in range(4):
            path = optics.ROOT/schedule/f'aligned-{i}.json.gz'
            files.add(path)
            d = worker._read(path)
            assert all(digest(k)==v for k,v in d['pins'].items())
            r = d['record']
            q = bus.pulses.sensor.encoder(np.asarray(r['history'][0][1]))
            t,pred = observation(r['history'],arm.Arm().pose(q)[0,2]+.026)
            target = next(e['time'] for e in r['tape']['events'] if e['kind']=='contact')
            offset = 1000*(pred[:,0]+t/60-target)
            errors.append(abs(offset))
            rows.append(dict(schedule=schedule,i=i,exposure=t,pred=pred.tolist(),contact=target,ms=offset.tolist()))
        means.append(np.mean(errors,axis=0))
    print('drop ms',means)
    merged = np.mean(means,axis=0)
    passed = bool(max(v[0] for v in means)<25 and all(v[0]<min(v[1:3]) for v in (mae[:,0],merged)))
    print('passed',passed)
    worker._write(ROOT/'screen.json',dict(passed=passed,roles=MODES,n=len(examples()[0]),held=len(held),
        mae=mae.tolist(),ms=np.array(means).tolist(),rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
