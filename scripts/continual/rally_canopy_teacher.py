"""CL1969. Optical practice for a drive with low variation of face and net clearance."""
from pathlib import Path
import json

import numpy as np

from .rally_rebuild_teacher import PRACTICE, CUTS, SHIFT, read, pins, cpu

ROOT = Path('artifacts/cl1969_rally_canopy')
PLAN = ROOT/'PROTOCOL.md'
LOCK = '4d4a63107ce399613794b22d45af3bb18024bc3a25b0d389391d81f7cc770ba4'
BANK = ROOT/'bank.npz'
META = ROOT/'acquisition.json'

# Nominal per-read speed allowances, expressed in radians per 60 Hz read.
SPEED = np.array([.040, .027, .030, .041, .041])


def fit(arm, shift, limits, f, *, steps=32):
    """Prior demonstrations only. Keep the terminal drive viable around its center."""
    scale = np.array([.51, .54, .51, .49, .61, .047, .033, .034, .045, .045, 6., .16, .47, .36])
    lo, hi = limits[1:]
    sign = np.sign(f[:, :1])
    lateral = abs(f[:, :1])
    zero = sign*0.
    bias = np.hstack([1.72*sign, -.42+2.1*lateral, -1.20+zero, .06+zero, -.735+1.14*sign])
    drive = np.hstack([-.030*sign, -.014+zero, -.013+zero, -.010+zero, -.01*sign])
    start = np.hstack([1.06*sign, -.43+zero, -1.28+zero, .38+zero, -.735+.78*sign])
    x0 = np.column_stack((f[:, 0], np.full(len(f), -1.53), f[:, 1]))
    vin = f[:, 3:]
    acc = np.array([0., 0., -9.81])-.13*np.linalg.norm(vin, axis=1, keepdims=True)*vin

    def residual(z, detail=False):
        count = len(z)//len(f)
        def expand(a):
            return np.repeat(a, count, axis=0)
        params = z*scale
        q = expand(bias)+params[:, :5]
        v = expand(drive)+params[:, 5:10]
        dt = (params[:, 10:11]-1.6)/60.
        s = expand(sign)
        time = 60.*(expand(f[:, 2:3])+dt)
        duration = .604+params[:, 11:12]
        x = expand(x0)+dt*(expand(vin)+.5*dt*expand(acc))
        velocity = expand(vin)+dt*expand(acc)
        # Check the central contact and one read either side. At the two
        # flanking times consider the same incoming velocity meeting the drive.
        back, now, ahead = np.split(arm.pose(np.vstack((q-v, q, q+v))), 3)
        normal = now[:, 3:]
        center = now[:, :3]+shift
        gap = x-center
        depth = np.sum(gap*normal, axis=1, keepdims=True)
        tangent = gap-depth*normal
        radius = np.linalg.norm(tangent, axis=1, keepdims=True)
        rate = (ahead-back)*30.
        drive_at_patch = np.sum(normal*rate[:, :3]-gap*rate[:, 3:], axis=1, keepdims=True)
        def rebound(n, push):
            return .90*velocity+n*(1.84*push-1.77*np.sum(velocity*n, axis=1, keepdims=True))
        out = rebound(normal, drive_at_patch)
        travel = -np.expm1(-.54*duration)/.54
        aim = np.hstack([-.15*s+params[:, 12:13], .71+params[:, 13:14], .78+9.81*(duration-travel)/.54])
        desired = (aim-x)/travel
        # A local velocity estimate for each adjacent half-interval.
        def margins(p, direction):
            n = .5*(p[:, 3:]+normal)
            chord = (p-now)*(60.*direction)
            velocity_at_patch = np.sum(n*chord[:, :3]-gap*chord[:, 3:], axis=1, keepdims=True)
            launch = rebound(n, velocity_at_patch)
            travel_y = np.clip(-x[:, 1:2]/np.maximum(launch[:, 1:2], .2), .06, .87)
            t = -np.log1p(-.54*travel_y)/.54
            clearance = x[:, 2:3]+launch[:, 2:3]*travel_y-9.81*(t-travel_y)/.54
            return np.hstack([(launch-out)/.12, np.minimum(0., clearance-1.08)/.045])
        poses = np.hstack([q-4.5*v, q+2.*v])
        violation = poses-np.clip(poses, np.tile(lo+.01, 2), np.tile(hi-.01, 2))
        debt = np.maximum(0., abs(q-4.*v-expand(start))-SPEED*(time-6.))
        error = np.hstack([(depth-.026)/.0014, tangent/.019, (out-desired)/.16,
                           np.maximum(0., radius-.055)/.008, violation/.0035,
                           np.maximum(0., abs(v)-SPEED)/.001, debt/.035, .48*z,
                           np.minimum(0., normal[:, 1:2]-.7)/.015, rate[:, 3:]/3.2,
                           margins(back, -1.), margins(ahead, 1.)])
        if detail:
            return np.hstack([q, v, dt*60., radius, depth, center, normal, drive_at_patch,
                              out, desired, duration, np.linalg.norm(rate[:, 3:], axis=1, keepdims=True),
                              np.sum(error**2, axis=1)[:, None]])
        return error

    z, eye = np.zeros((len(f), len(scale))), np.eye(len(scale))
    damping = np.full((len(z), 1, 1), 2.)
    for _ in range(steps):
        e = residual(z)
        probes = (z[:, None]+.0001*eye).reshape(-1, len(scale))
        j = (residual(probes).reshape(len(z), len(eye), -1)-e[:, None])/.0001
        step = np.linalg.solve(j@j.transpose(0, 2, 1)+damping*eye, j@e[:, :, None])[:, :, 0]
        trial = np.clip(z-step, -1., 1.)
        better = (residual(trial)**2).sum(1) < (e**2).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better, .45, 5.)[:, None, None], .001, 1.e7)
    return residual(z, True)


def examples(games):
    high = [r['choice']['f'] for g in games for r in g['requests'][1:] if r['choice']['f'][1] > 1.14]
    # Include high practice and its visible context. No physical trial assignments.
    x = np.repeat(high, 30, axis=0)
    rng = np.random.default_rng(1969)
    x += rng.normal(size=x.shape)*[.065, .032, .020, .18, .15, .24]
    x[::30] = high
    x = x[(abs(x[:, 0]) < .48) & (x[:, 1] >= 1.12)]
    return np.vstack((x, x*[-1, 1, 1, -1, 1, 1]))


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    assert not BANK.exists() and not META.exists() and pins([PLAN])[str(PLAN)] == LOCK
    arm = body.Arm()
    shift = np.load(SHIFT)['shift']
    limits = np.array(read(CUTS)['limits'])
    keys = examples(read(PRACTICE)['games'])
    values = np.vstack([fit(arm, shift, limits, block) for block in np.array_split(keys, 16)])
    assert np.isfinite(values).all()
    with BANK.open('xb') as f:
        np.savez_compressed(f, keys=keys, values=values)
    files = [PLAN, Path(__file__), body.MODEL, body.__file__, SHIFT, CUTS, PRACTICE, BANK,
             read.__code__.co_filename]
    info = dict(examples=len(keys), pins=pins(files), cpu=cpu())
    META.write_text(json.dumps(info, indent=2)+'\n')
    print(len(keys), np.round(np.percentile(values[:, [11, 12, -2, -1]], [10, 50, 90], axis=0), 3), cpu())


if __name__ == '__main__':
    run()
