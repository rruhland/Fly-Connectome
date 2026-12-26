"""CL1429. Repeated vertical energy budget. Offline only, no deployment imports."""
from contextlib import contextmanager
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
from tempfile import TemporaryDirectory
from time import process_time
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

ROOT = Path('artifacts/cl1429_cycle_speed')
STARTS = ROOT.parent/'cl1400_pitch_space/starts.json'
CPP = Path(__file__).with_name('fast_impact.cpp')
LEVELS = (.565, .680, .760, .840)
CYCLES = range(6, 13)
K = np.arange(1, 23)
CLOCK = np.where(K==5,.21,np.where(K==21,.96,(K-(K>5)-(K>21))/20))
DT = np.diff(CLOCK, prepend=0)/30
GRAVITY = 9.81/600 * ((K!=6)&(K!=22))
WARM = 300
LATE = 6


def flight(n, phase):
    """The discrete velocity giving equal height exactly n exchanges later."""
    index = (np.arange(n*22)+phase+1)%22
    dv = np.cumsum(GRAVITY[index])
    dt = DT[index]
    up = dv@dt/dt.sum()
    down = dv[-1]-up
    z = np.cumsum((up-dv)*dt)
    assert abs(z[-1]) < 1e-10 and z.max() >= .045
    return float(up),float(down),float(z.max())


def required(up, down, level):
    return max(.05,(up-level*down)/(1+level))


def tracer_source():
    # Retain every actuator step, position, disturbance and flex operation.
    # Replace the ball with a probe at the moving blade center.
    text = CPP.read_text()
    start, stop = 'double gap0=', 'face=next; n0=n;'
    assert text.count(start)==text.count(stop)==1
    return text[:text.index(start)]+"""
            auto sample = hits+5*(j*22+k-1);
            sample[0]=(next[2]-face[2])/dt;
            sample[1]=n[1];
            for(int i=1;i<=3;i++) sample[i+1]=(a[i]-s.ready[i])/(rad*tick);
            """+text[text.index(stop):]


@contextmanager
def tracer():
    with TemporaryDirectory() as temp:
        target = Path(temp)/'trace.so'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-shared','-fPIC',
                        '-x','c++','-','-o',str(target)],input=tracer_source(),text=True,check=True)
        fn = ctypes.CDLL(str(target)).impact
        vec = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        fn.argtypes = [vec,vec,ctypes.c_int,ctypes.c_int,ctypes.c_int,vec]
        fn.restype = None
        def run(p,u):
            p,u = (np.ascontiguousarray(a,dtype=float) for a in (p,u))
            if (p.shape!=(142,) or u.ndim!=3 or u.shape[2]!=5 or not np.isfinite(p).all()
                    or not np.isfinite(u).all() or np.any(np.diff(p[58:106:4])<=0)):
                raise ValueError('Invalid diagnostic trace')
            b,length,_ = u.shape
            out = np.empty((b,length,22,5))
            fn(p,u,b,length,22*length,out)
            return out
        yield run


def impulse(run,params,eps=.05):
    p = np.array(params)
    p[106] = 0.
    u = np.tile(p[110:115],(6,WARM,1))
    u[:3,0,1:4] += eps*np.eye(3)
    u[3:,0,1:4] -= eps*np.eye(3)
    speed = run(p,u)[:,:,:,0]
    h = ((speed[:3]-speed[3:])/(2*eps)).transpose(1,2,0)
    assert np.max(abs(h[-15:]))<1e-8
    return h


def fold(h,n):
    """Response at step zero to cyclic commands indexed from zero."""
    a = np.zeros((n,22,3))
    np.add.at(a,(-np.arange(len(h)))%n,h)
    return a.transpose(1,0,2)


def cyclic_diff(x,order=1):
    for _ in range(order):
        x = x-np.roll(x,1,axis=0)
    return x


def constraints(origin,n,cap):
    velocity = cyclic_diff(np.eye(n))
    acceleration = cyclic_diff(velocity)
    A = np.kron(np.vstack([velocity,-velocity,acceleration,-acceleration]),np.eye(3))
    b = np.repeat([8.,8.,float(cap),float(cap)],3*n)
    bounds = np.tile(np.column_stack((np.maximum(-34,-34-origin),np.minimum(34,34-origin))),(n,1))
    return A,b,bounds


def maximize(linear,system,robust):
    n = len(linear)
    A,b,bounds = system
    offsets = (-1,0,1) if robust else (0,)
    rows = np.array([np.roll(linear,i,axis=0).ravel() for i in offsets])
    if robust:
        A = np.vstack([np.column_stack([A,np.zeros(len(b))]),np.column_stack([-rows,np.ones(len(rows))])])
        b = np.r_[b,np.zeros(len(rows))]
        bounds = np.vstack([bounds,[-np.inf,np.inf]])
        c = np.r_[np.zeros(n*3),-1.]
    else:
        c = -rows[0]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','Unrecognized options detected',category=OptimizeWarning)
        result = linprog(c,A,b,bounds=bounds,method='highs',options={'threads':1})
    assert result.success, result.message
    u = result.x[:3*n]
    assert (A@result.x-b).max()<1e-6
    assert abs((rows@u).min()+result.fun)<1e-6
    return float(-result.fun),u.reshape(n,3)


def validate(u,origin,cap):
    assert abs(u).max()<=34+1e-6 and abs(u+origin).max()<=34+1e-6
    assert abs(cyclic_diff(u)).max()<=8+1e-6
    assert abs(cyclic_diff(u,2)).max()<=cap+1e-6


def integer(u,origin,cap):
    # Use deterministic nearest choices with constrained cyclic transitions.
    # At each joint retain the minimum total rounding error per adjacent pair.
    out = np.zeros_like(u)
    for axis,y in enumerate(u.T):
        lo,hi = max(-34,-34-origin[axis]),min(34,34-origin[axis])
        options = [range(int(max(lo,np.ceil(v-1.5))),int(min(hi,np.floor(v+1.5)))+1) for v in y]
        best = None
        for a in options[0]:
            for b in options[1]:
                if abs(a-b)>8:
                    continue
                paths = {(a,b):((a-y[0])**2+(b-y[1])**2,[a,b])}
                for j,o in enumerate(options[2:],2):
                    nxt = {}
                    for (x,z),(loss,q) in paths.items():
                        for v in o:
                            if abs(v-z)>8 or abs(v-2*z+x)>cap:
                                continue
                            candidate = (loss+(v-y[j])**2,q+[v])
                            if (z,v) not in nxt or candidate<nxt[(z,v)]:
                                nxt[(z,v)] = candidate
                    paths = nxt
                for (x,z),candidate in paths.items():
                    if abs(a-z)<=8 and max(abs(a-2*z+x),abs(b-2*a+z))<=cap:
                        if best is None or candidate<best:
                            best = candidate
        if best is None:
            raise ValueError('No close integer trajectory')
        out[:,axis] = best[1]
    validate(out,origin,cap)
    return out


def motion(q):
    v = cyclic_diff(q)
    a = cyclic_diff(v)
    return dict(peak_step=abs(v).max(0).tolist(),peak_change=abs(a).max(0).tolist(),
                rms_step=np.sqrt((v**2).mean(0)).tolist(),
                rms_change=np.sqrt((a**2).mean(0)).tolist(),
                turns=((v*np.roll(v,1,axis=0))<0).sum(0).tolist())


def join(u,reps):
    """Reach the periodic trajectory from rest, respecting step and change bounds."""
    cap = 4 if abs(cyclic_diff(u,2)).max()<=4.000001 else 8
    d = cyclic_diff(u)
    x = np.tile(u,(reps,1))
    for j in range(3):
        # Hold the predecessor of a low-speed step, then enter at that step.
        at = 12+int(np.flatnonzero(abs(np.roll(d[:,j],-12))<=cap+1e-6)[0])
        z = x[at-1,j]
        x[:at,j] = np.sign(z)*np.minimum(abs(z),4*np.arange(1,at+1))
    v = np.diff(x,axis=0,prepend=np.zeros((1,3)))
    assert abs(v).max()<=8+1e-6
    assert abs(np.diff(v,axis=0,prepend=np.zeros((1,3)))).max()<=cap+1e-6
    return x


def inspect(run,p,u,phase,robust,sign):
    p = p.copy()
    p[106] = sign
    n = len(u)
    reps = (WARM+n-1)//n+LATE+1
    command = np.tile(p[110:115],(reps*n,1))
    command[:,1:4] += join(u,reps)
    trace = run(p,command[None])[0]
    offsets = np.array([-1,0,1] if robust else [0])
    # Use complete late cycles including the exchange preceding step zero.
    i = (reps-1-LATE+np.arange(LATE))*n
    x = trace[i[:,None]+offsets,phase]
    center = trace[i,phase]
    end = trace[i[0]:i[-1]+n,-1,2:]
    return dict(minimum=float(x[:,:,0].min()),maximum=float(x[:,:,0].max()),
                speed=center[:,0].tolist(),angles=np.degrees(np.arcsin(center[:,1])).tolist(),
                measured=motion(end))


def evaluate(run,r):
    p = np.array(r['params'])
    o = p[111:114]
    h = impulse(run,p)
    data = dict(seed=r['seed'],history=r['history'],group=r['group'],origin=o.tolist(),
                sign=p[106],conditions={})
    for name,cap,robust in [('periodic',8,False),('smooth',4,False),('early_late',8,True),('long',8,False)]:
        cache = {}
        rows = []
        best = None
        for n in CYCLES:
            k = 24 if name=='long' else n
            if k not in cache:
                system = constraints(o,k,cap)
                cache[k] = [maximize(x,system,robust) for x in fold(h,k)]
            for phase,(limit,u) in enumerate(cache[k]):
                validate(u,o,cap)
                up,down,rise = flight(n,phase)
                threshold = (up-limit)/(down+limit) if limit>.05 else None
                margin = [limit-required(up,down,e) for e in LEVELS]
                row = dict(n=n,k=k,phase=phase,limit=limit,threshold=threshold,margin=margin)
                rows.append(row)
                if best is None or margin[1]>best[0]['margin'][1]:
                    best = row,u
        choice,u = best
        q = integer(u,o,cap)
        phase = choice['phase']
        checks = {key:inspect(run,p,path,phase,robust,sign)
                  for key,path,sign in [('continuous',u,0),('rounded',q,0),('signed',q,p[106]),('opposite',q,-p[106])]}
        data['conditions'][name] = dict(choice=choice,margin=np.max([a['margin'] for a in rows],0).tolist(),
                    threshold=min(a['threshold'] for a in rows if a['threshold'] is not None),
                    limits=np.array([a['limit'] for a in rows]).reshape(len(CYCLES),22).tolist(),
                    command=q.astype(int).tolist(),motion=motion(q),checks=checks)
    return data


def main():
    t = process_time()
    from . import sliding_impact
    raw = json.loads(STARTS.read_text())
    selected = {}
    for r in raw['rows']:
        if 'params' in r:
            selected.setdefault((r['history'],r['group']),r)
    assert len(selected)==8
    with sliding_impact.runtime() as test:
        base = sliding_impact.verify(test,raw['rows'])
    rows = []
    with tracer() as run:
        for r in selected.values():
            d = evaluate(run,r)
            rows.append(d)
            print(r['seed'],[(k,round(v['threshold'],3),round(v['margin'][1],3))
                              for k,v in d['conditions'].items()],flush=True)
    summary = {}
    for name in rows[0]['conditions']:
        items = [r['conditions'][name] for r in rows]
        summary[name] = dict(passes=(np.array([i['margin'] for i in items])>=0).sum(0).tolist(),
                             threshold=float(np.median([i['threshold'] for i in items])))
    files = [ROOT/'PROTOCOL.md',STARTS,CPP,Path(__file__),Path(sliding_impact.__file__),sliding_impact.CONTACT]
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = dict(levels=LEVELS,cycles=list(CYCLES),phases=CLOCK.tolist(),verification=base,
                  rows=rows,summary=summary,cpu=process_time()-t+child.ru_utime+child.ru_stime,
                  pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(summary,result['cpu'])


if __name__=='__main__':
    main()
