"""CL1960 optical practice only. Fit a rear drive against the moving contact patch."""
from pathlib import Path
import gzip
import json
import resource
from time import process_time

import numpy as np

ROOT = Path('artifacts/cl1960_rally_rebuild')
PLAN = ROOT/'PROTOCOL.md'
LOCK = 'a0b91afb3dde2fed16fded22daf141804e24465282c71abacfab57072c46464d'
BANK = ROOT/'bank.npz'
META = ROOT/'practice.json'
PRACTICE = Path('artifacts/cl909_intercept_games/carry/live-3.json.gz')
CUTS = Path('artifacts/cl1935_stroke_phase/panel_909.json.gz')
SHIFT = Path('artifacts/cl159_signed_gap/observations.npz')


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def cpu():
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+child.ru_utime+child.ru_stime


def pins(paths):
    import hashlib
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted({Path(f).resolve().relative_to(Path.cwd()) for f in paths})}


def fit(arm, shift, limits, start, keys, *, steps=30):
    """Numerically fit a connected family of shots at constant terminal velocity."""
    side = np.sign(keys[:, :1])
    lo, hi = limits[1:]
    # Pan and roll oppose one another, with the sleeve nearest to the ordinary start.
    bias = np.hstack((-1.43*side, np.broadcast_to([-.92, -1.26, -.08], (len(side), 3)),
                      -.72+1.18*side))
    scale = np.array([.86, .60, .64, .62, .74, .038, .026, .029, .042, .042, 7.5, .15, .42, .31])
    cap = np.array([.041, .026, .034, .042, .043])

    def loss(z, details=False):
        repeat = len(z)//len(keys)
        f = np.repeat(keys, repeat, axis=0)
        base = np.repeat(bias, repeat, axis=0)
        dx = z*scale
        q = base+dx[:, :5]
        v = dx[:, 5:10]
        dt = (dx[:, 10:11]-1.)/60.
        inbound = f[:, 3:]
        drag = -.13*np.linalg.norm(inbound, axis=1, keepdims=True)
        a = np.array([0., 0., -9.81])+drag*inbound
        initial = np.column_stack((f[:, 0], np.full(len(f), -1.53), f[:, 1]))
        x = initial+dt*(inbound+.5*dt*a)
        velocity = inbound+a*dt
        p, ahead = np.split(arm.pose(np.vstack((q, q+.01*v))), 2)
        center = p[:, :3]+shift
        n = -p[:, 3:]
        speed = (ahead-p)*6000.
        gap = x-center
        depth = np.sum(gap*n, axis=1, keepdims=True)
        tangent = gap-depth*n
        # For rigid motion d(n·gap)/dt = 0 at a material point carried by the blade.
        drive = np.sum(n*speed[:, :3]+gap*speed[:, 3:], axis=1, keepdims=True)
        out = .90*velocity+n*(1.84*drive-1.77*np.sum(velocity*n, axis=1, keepdims=True))
        duration = .68+dx[:, 11:12]
        travel = -np.expm1(-.54*duration)/.54
        destination = np.hstack((dx[:, 12:13], .71+dx[:, 13:14], .78+9.81*(duration-travel)/.54))
        goal = (destination-x)/travel
        radius = np.linalg.norm(tangent, axis=1, keepdims=True)
        duration_to_meet = (f[:, 2:3]+dt)*60.
        prep = q-4.*v
        poses = np.column_stack((prep, q+2.*v))
        excess = poses-np.clip(poses, np.tile(lo, 2), np.tile(hi, 2))
        travel_debt = np.maximum(0., abs(prep-start)-(duration_to_meet+12.)*cap)
        # Preserve room along the disk for optical and timing error.
        drift = velocity-speed[:, :3]
        lateral = drift-n*np.sum(n*drift, axis=1, keepdims=True)
        radius_late = np.linalg.norm(tangent+lateral/120., axis=1, keepdims=True)
        radius_early = np.linalg.norm(tangent-lateral/120., axis=1, keepdims=True)
        error = np.hstack(((depth-.026)/.0018, tangent/.024, (out-goal)/.16,
                           excess/.004, travel_debt/.040, .58*z,
                           np.maximum(0., radius_late-.055)/.009,
                           np.maximum(0., radius_early-.055)/.009,
                           np.minimum(0., n[:, 1:2]-.69)/.02, speed[:, 3:]/3.3))
        if details:
            return np.column_stack((q, v, dt*60., radius, drive, out, goal, duration,
                                    np.linalg.norm(travel_debt, axis=1), (error**2).sum(1)))
        return error

    z, eye = np.zeros((len(keys), len(scale))), np.eye(len(scale))
    damping = np.full((len(z), 1, 1), 2.)
    for _ in range(steps):
        e = loss(z)
        probes = (z[:, None]+.0001*eye).reshape(-1, len(scale))
        j = (loss(probes).reshape(len(z), len(eye), -1)-e[:, None])/.0001
        change = np.linalg.solve(j@j.transpose(0, 2, 1)+damping*eye, j@e[:, :, None])[:, :, 0]
        trial = np.clip(z-change, -1., 1.)
        better = (loss(trial)**2).sum(1) < (e**2).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better, .45, 5.)[:, None, None], .001, 1.e7)
    return loss(z, True)


def samples(games):
    high = []
    for g in games:
        for r in g['requests'][1:]:
            f = r['choice']['f']
            if f[1] > 1.13:
                high.append(f)
    # Symmetric coverage in the optical coordinates. No synthetic games.
    x = np.repeat(np.asarray(high), 22, axis=0)
    rng = np.random.default_rng(1960)
    x += rng.normal(size=x.shape)*[.075, .037, .021, .15, .17, .28]
    x[::22] = high
    x = np.vstack((x, x*[-1, 1, 1, -1, 1, 1]))
    return x[(abs(x[:, 0]) > .035) & (abs(x[:, 0]) < .46)]


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    assert not BANK.exists() and not META.exists()
    assert pins([PLAN])[str(PLAN)] == LOCK
    games = read(PRACTICE)['games']
    ref = np.asarray(games[0]['points'][0]['obs'][games[0]['requests'][1]['tick']][3][:5])
    limits = np.asarray(read(CUTS)['limits'])
    shift = np.load(SHIFT)['shift']
    keys = samples(games)
    arm = body.Arm()
    codes = np.vstack([fit(arm, shift, limits, ref, x) for x in np.array_split(keys, 12)])
    assert np.all(np.isfinite(codes))
    with BANK.open('xb') as f:
        np.savez_compressed(f, keys=keys, codes=codes)
    sources = [PLAN, __file__, body.MODEL, body.__file__, PRACTICE, CUTS, SHIFT, BANK]
    meta = dict(start=ref.tolist(), n=len(keys), cpu=cpu(), pins=pins(sources))
    META.write_text(json.dumps(meta, indent=2)+'\n')
    print(meta['n'], np.round(np.percentile(codes[:, [11, -2, -1]], [10, 50, 90], axis=0), 3), cpu())


if __name__ == '__main__':
    run()
