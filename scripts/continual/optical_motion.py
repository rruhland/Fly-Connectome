"""CL661. Predict future observations from past displacement in the camera stream."""
from functools import lru_cache
from pathlib import Path
from time import process_time
import numpy as np
from . import crossing_memory as screen
from .crossing_memory import raw,optics,bus,worker,digest

ROOT = Path('artifacts/cl661_optical_motion')
H = 14


def windows(records,n,h):
    t,x = records[:,0],records[:,1:]
    a = np.lib.stride_tricks.sliding_window_view(x,n+h,axis=0).transpose(0,2,1)
    valid = np.isfinite(a).all(axis=(1,2)) & (abs(t[n+h-1:]-t[:len(a)]-(n+h-1)/30)<1.e-6)
    return a[valid]


def secant(x):
    return (x[...,-1,:]-x[...,0,:])/(x.shape[-2]-1)


def robust(x,y):
    w = np.ones(len(x))
    for _ in range(6):
        w /= w.sum()
        a,b = w@x,w@y
        p,q = x-a,y-b
        k = np.sum(w[:,None]*p*q)/np.sum(w[:,None]*p*p)
        offset = b-k*a
        error = np.linalg.norm(y-k*x-offset,axis=1)
        w = 1./(1.+(error/max(.001,np.median(error)))**2)
    return np.r_[k,offset]


@lru_cache(1)
def fit():
    records = raw.positions(raw.SOURCE)
    models,counts = [],[]
    for n in range(3,7):
        block = []
        for h in range(1,H+1):
            a = windows(records,n,h)
            # Remove clear interruptions from the practice data, including
            # bounces. The held set retains them for the forecast comparison.
            a = a[(np.linalg.norm(np.diff(a,n=2,axis=1),axis=-1)<.05).all(axis=1)]
            counts.append(len(a))
            block.append(robust(secant(a[:,:n]),a[:,-1]-a[:,n-1]))
        models.append(block)
    weights = np.array(models)
    assert np.isfinite(weights).all()
    return weights,counts


def path(obs,coeff):
    n = len(obs)
    if not 3<=n<=6 or not np.isfinite(obs).all():
        raise ValueError('Expected three to six successive positions')
    v = secant(obs)
    return np.concatenate((obs[-1:],obs[-1]+coeff[n-3,:,:1]*v+coeff[n-3,:,1:]))


def crossing(predicted,plane):
    for i,(a,b) in enumerate(zip(predicted,predicted[1:])):
        if a[2]>=plane>b[2]:
            f = (a[2]-plane)/(a[2]-b[2])
            v = (b-a)*30
            return (i+f)/30,(a+f*(b-a))[:2],v
    return None


def check_held(weights):
    out = []
    for n in range(3,7):
        a = windows(raw.positions(raw.HELD),n,2)
        x = secant(a[:,:n])
        actual = a[:,n:]-a[:,n-1:n]
        prediction = x[:,None,:]*weights[n-3,:2,:1]+weights[n-3,:2,1:]
        error = lambda delta: (1000*np.median(np.linalg.norm(delta-actual,axis=2),axis=0)).tolist()
        out.append(dict(n=n,count=len(a),learned=error(prediction),constant=error(x[:,None,:]*np.arange(1,3)[:,None])))
    return out


def report():
    from scripts.experimental import tt1065_rotary_transfer as arm
    begin = process_time()
    files = {Path(__file__),Path(raw.__file__),Path(screen.__file__),Path(arm.__file__),arm.MODEL,
             raw.SOURCE,raw.HELD,Path(bus.pulses.sensor.__file__),ROOT/'PROTOCOL.md',optics.ROOT/'results.json'}
    w,counts = fit()
    checks = check_held(w)
    print(min(counts),max(counts),checks)
    rows,mean = [],[]
    for mode in ('normal','missing'):
        errors = []
        for i in range(4):
            src = optics.ROOT/mode/f'aligned-{i}.json.gz'
            files.add(src)
            d = worker._read(src)
            assert all(digest(k)==v for k,v in d['pins'].items())
            r = d['record']
            q = bus.pulses.sensor.encoder(np.asarray(r['history'][0][1]))
            plane = arm.Arm().pose(q)[0,2]+.026
            ticks,points = zip(*[(j-4,x[:3]) for j,(x,*_) in enumerate(r['history']) if x is not None][:3])
            assert tuple(np.diff(ticks))==(2,2)
            obs = np.array(points)
            direct = crossing(path(obs,w),plane)
            v = secant(obs)[2]*30
            depth = obs[-1,2]-plane
            down = -v+9.81/30
            forecast = [direct[0] if direct is not None else None,-depth/v,
                        2*depth/(down+np.sqrt(down*down+19.62*depth))]
            target = next(e['time'] for e in r['tape']['events'] if e['kind']=='contact')
            ms = [None if t is None else float(1000*(ticks[-1]/60+t-target)) for t in forecast]
            rows.append(dict(mode=mode,id=i,tick=ticks[-1],contact=target,errors=ms,
                             velocity=None if direct is None else direct[2].tolist()))
            errors.append(ms)
        mean.append(np.mean(np.abs(np.asarray(errors,dtype=float)),axis=0))
    a = np.asarray(mean)
    passed = bool((a[:,0]<25).all() and a[:,0].sum()<a[:,1].sum() and
                  all(v['learned'][1]<v['constant'][1] for v in checks))
    print(a,passed)
    worker._write(ROOT/'results.json',dict(counts=counts,coefficients=w.tolist(),held=checks,rows=rows,
        mae=[[float(v) if np.isfinite(v) else None for v in row] for row in mean],passed=passed,
        cpu=process_time()-begin,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()
