"""CL2048. Offline estimation on measured, earlier movements. No device paths."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import process_time
import json
import numpy as np
from . import measured_mirror_score as source, paddle_mirror as mirror, field_drops as drops

c = mirror.court
ROOT = Path("artifacts/cl2048_desk_fit")
PLAN = ROOT / "PROTOCOL.md"
N = 4096
FIELDS = ("age_ms", "scale", "tilt_deg", "spin_x", "body", "mu", "elastic", "damping", "recoil")
OBS = ("cost", "joint", "covered", "horizontal", "vertical", "first_ms", "second_ms",
       "first_speed", "first_ratio", "second_speed", "second_ratio", "drift", "second", "valid")


def candidates():
    # Geometry, contact law and nuisance factors are shared across recordings.
    rng = np.random.default_rng(204800)
    age = rng.choice([15., 25., 35., 40., 45., 55., 65., 75.], N)
    scale = rng.choice([.87, .93, 1., 1.07, 1.13], N)
    tilt = rng.uniform(-5., 7., N)
    spin = rng.uniform(-40., 25., N)
    body = rng.integers(0, 4, N)
    mu = rng.uniform(.08, .3, N)
    e = rng.uniform(.41, .79, N)
    varied = rng.integers(0, 2, N)
    damping = varied * rng.uniform(.20, .8, N)
    recoil = varied * rng.uniform(0., .045, N)
    alternatives = [[40., 1., a, b, 0, .19, .54, 0., 0.] for a,b in ((0.,0.),(4.,0.),(0.,-25.))]
    return np.vstack((alternatives, np.column_stack(
        (age, scale, tilt, spin, body, mu, e, damping, recoil))))


@lru_cache(maxsize=1)
def observations():
    frames = dict(source.images())
    recs = [a for a in source.motors() if a.key in frames]
    return {r.key: (frames[r.key], mirror.resample(r.motion.time_s,
                           r.motion.pitch_deg * 4096./360.)) for r in recs}


def parameters(xs, position, velocity):
    # CL1953 Ready pose, level normal and pitch tilt convention.
    base = drops.models()[0]
    base = np.stack([c.stationary(p, [0.,0.,.2], tilt=0.) for p in base])
    p = base[xs[:,4].astype(int)]
    p[:,106] = 0.
    a = p[:,108] = np.deg2rad(xs[:,2])
    x,y,z = p[:,121:124].T.copy()
    h = np.hypot(x,z)
    p[:,121:124] = (np.cos(a)[:,None]*p[:,121:124]+
                    np.sin(a)[:,None]*np.column_stack([-y*x/h, h, -y*z/h]))
    p[:,109], p[:,141:144] = xs[:,6], xs[:,[5,7,8]]
    p[:,115:118], p[:,118:121], p[:,138] = position, velocity, xs[:,3]
    return p


def sample(clock, path, t):
    # t is exposure center relative to activation. No extrapolated observations.
    i = np.searchsorted(clock, t).clip(1,len(clock)-1)
    u = ((t-clock[i-1])/(clock[i]-clock[i-1])).clip(0.,1.)
    k = np.arange(len(t))[:,None]
    return path[k,i-1]*(1.-u[:,:,None])+path[k,i]*u[:,:,None]


def score(xs, frames, q, incoming):
    state = np.asarray([incoming[tuple(x[:2])] for x in xs])
    p = parameters(xs, state[:,0], state[:,1])
    valid = (p[:,115:118]*p[:,121:124]).sum(1) > .026
    start = mirror.Replay(p)
    lo, hi = frames.lows()
    keep = np.arange(lo,hi+1)
    keep = keep[np.isfinite(frames.xy[keep]).all(axis=1)]
    t = .001*(frames.stamp_ms[None,keep]-xs[:,:1])
    n = min(len(q),int(np.ceil((t.max()+.120)*30)))
    u = start.play(np.broadcast_to(q[:n],(len(p), n, 3)))
    a = np.concatenate((start.start[:,None,:],u.reshape(len(u),-1,26)), axis=1)
    clock = a[0,:,0]
    assert np.all(np.diff(clock)>0) and np.array_equal(a[:,:,0], np.broadcast_to(clock,a.shape[:2]))
    # Time stamps outside support do not count even if endpoint clipping gives a number.
    supported = (valid[:,None] & (t>=0) & (t<=clock[-1]) &
                 (sample(clock,a[:,:,c.LIVE,None],t)[:,:,0] > .999999))
    ball, face = [source.lens().project(sample(clock,a[:,:,k],t)) for k in (c.BALL,c.FACE)]
    xy = (ball-face)*[1.,-1.] / (xs[:,1,None,None]*source.radius(1.))
    abs_diff = np.abs(xy-frames.xy[None,keep])
    delta = np.where(supported[:,:,None],abs_diff,4.)
    mae = delta.mean(1)
    hits = (a[:,:,c.CLOSING] > 0)&valid[:,None]
    first = np.argmax(hits,axis=1)
    second = np.argmax(hits & (np.arange(len(clock)) > first[:,None]),axis=1)
    hit_rows = a[np.arange(len(p))[:,None],np.column_stack([first,second])]
    windows = np.abs(hit_rows[:,:,0]-t[:,[0,-1]])*1000.
    err = np.where(hit_rows[:,:,c.CLOSING]>0., np.minimum(120.,windows), 120.)
    cost = np.minimum(4.,delta).mean((1,2)) + err.mean(1)/40.
    joint = np.all(supported,axis=1) & (mae<=1.).all(1) & (err<=40.).all(1)
    drift = np.where(supported[:,[0,-1]].all(1), xy[:,-1,0]-xy[:,0,0], 0.)
    return np.column_stack([cost,joint,supported.mean(1),mae,err,
              hit_rows[:,0,c.CLOSING],hit_rows[:,0,c.APPARENT],
              hit_rows[:,1,c.CLOSING],hit_rows[:,1,c.APPARENT],drift,second>0,valid])


def grid():
    xs = candidates()
    data = []
    origin = []
    for key, (frames, q) in observations().items():
        # This short fit uses a lens scale, three observed marks and nominal gravity.
        incoming = {key:source.incoming(frames,*key) for key in set(map(tuple, xs[:,:2]))}
        rows = np.vstack([score(xs[j:j+128], frames, q, incoming) for j in range(0,len(xs),128)])
        assert np.isfinite(rows).all()
        data.append(rows)
        origin.append(np.array([incoming[tuple(x[:2])] for x in xs]))
        print(key, len(rows), round(process_time(),2), flush=True)
    return xs, np.stack(data,axis=1), np.stack(origin,axis=1)


def shortlist(xs, past):
    if past.shape!=(len(xs),4,len(OBS)):
        raise ValueError("Use only the first four recordings")
    cost = past[:,:,0].mean(1)
    code = (xs[:,7]>0)*4+(abs(xs[:,3])>=14.)*2+(abs(xs[:,2])>=2.5)
    models = []
    for k in range(8):
        allowed = np.flatnonzero(code==k)
        models.append(int(allowed[np.argmin(cost[allowed])]))
    assert np.argmin(cost) in models
    return int(np.argmin(cost)), models


def pins(files):
    root = Path.cwd()
    return {str(Path(f).resolve().relative_to(root)):sha256(Path(f).read_bytes()).hexdigest()
            for f in sorted(map(Path,files))}


def run():
    t = process_time()
    xs,a,origin = grid()
    best, chosen = shortlist(xs,a[:,:4])
    path = ROOT/"fit.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, candidates=xs, measurements=a, incoming=origin)
    files = {Path(__file__), PLAN, path, mirror.SOURCE, c.CPP, c.CPP.with_name("fast_impact.cpp"),
             c.CPP.with_name("sliding_impact.inc"), drops.OLD, drops.CURVES,
             *[Path(m.__file__) for m in (mirror,c,source,source.model,source.camera,drops)]}
    rec = dict(best=best, chosen=chosen, fields=FIELDS, observations=OBS, pins=pins(files),
               public={source.DESK+k+".csv":v for k,v in source.PINS.items()}, cpu=process_time()-t)
    with (ROOT/"selection.json").open("x") as f:
        json.dump(rec,f,indent=2,allow_nan=False)
        f.write("\n")
    print(best, chosen)


if __name__ == "__main__":
    run()
