"""CL1656. Numerical outer bound on possible third-contact radii after a fixed launch."""
from contextlib import contextmanager
from itertools import product
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from . import delayed_reach as audit
from .delayed_reach import ROOT, fork, cpu_time, pins

STEP = 2*np.pi/4096
F = np.r_[.05, .1, .15, .2, .21, np.arange(5, 20)/20, .96, 1.]
TOL = 1.e-7


@contextmanager
def positions():
    """Retain exact corrected positions alongside the ordinary impact fields."""
    source = fork.source()
    assert source.count('auto hit=hits+5*count++;') == 1
    source = source.replace('Mode modes[]=', 'limit/=2; Mode modes[]=')
    source = source.replace('auto hit=hits+5*count++;',
                            'for(int a=0;a<3;a++)hits[5*(limit+count)+a]=p[a]; auto hit=hits+5*count++;')
    with patch.object(fork, 'source', lambda: source), fork.runtime() as read:
        yield lambda r: read(r['params'], np.array([r['tape']]), limit=32)[0, 17, :3]


def clock(steps):
    j = np.repeat(np.arange(steps), len(F))
    f = np.tile(F, steps)
    return j, f, np.diff(j+f, prepend=0)/30


def free_ball(p, contact, point, steps):
    j, f, dt = clock(steps)
    t = (p[107]+j+f)/30
    age = t-contact['time']
    assert abs(age).min() < 1.e-10 and abs(point[2]-contact['z']) < 1.e-10
    gravity = (age > 1.e-10) & (f != .25) & (f != 1.)
    ball = point+np.outer(age, contact['outgoing'])
    ball[:, 2] -= (np.cumsum(gravity)*dt).cumsum()*9.81/600
    return t, age, ball


def angles(p, u, cut, accel, caps, signs=None):
    """Position boxes after cut, including fixed histories and all later wave signs."""
    stop = len(u)
    j, f, _ = clock(stop)
    origin = p[110:115]
    # Independent marginal command bounds. The relaxation discards correlations.
    low, high = u.copy(), u.copy()
    down = up = u[cut-1, 1:4]-u[cut-2, 1:4]
    for i in range(cut, stop):
        down, up = np.maximum(-caps[i], down-accel[i]), np.minimum(caps[i], up+accel[i])
        low[i, 1:4] = np.maximum(np.maximum(-34, origin[1:4]-34), low[i-1, 1:4]+down)
        high[i, 1:4] = np.minimum(np.minimum(34, origin[1:4]+34), high[i-1, 1:4]+up)
    if signs is not None:
        m = (cut+stop)//2
        half = (low[m, 1:4]+high[m, 1:4])//2
        # Every possible command is in one of eight octants at m.
        # Rate limits propagate the new box in both directions.
        distance = 8*abs(np.arange(cut, stop)[:, None]-m)
        sl = (slice(cut, None), slice(1, 4))
        low[sl] = np.maximum(low[sl], np.where(signs, half+1-distance, -34))
        high[sl] = np.minimum(high[sl], np.where(signs, 34, half+distance))
        if np.any(low > high):
            return None
    center, radius = (low+high)/2, (high-low)/2
    mid = np.zeros((stop+2, 5))
    width = mid.copy()
    gains = p[31:58].reshape(3, 9)
    w = np.diff(gains, axis=1, prepend=np.zeros((3, 1)))
    for axis in (1, 2, 3):
        past = np.r_[np.full(10, origin[axis]), center[:, axis]]
        mid[:, axis] = np.convolve(past, w[axis-1], mode='valid')
        width[:, axis] = np.convolve(np.r_[np.zeros(10), radius[:, axis]], abs(w[axis-1]), mode='valid')
    for axis in (0, 4):
        mid[1, axis] = origin[axis]
        for i in range(stop):
            mid[i+2, axis] = .35*mid[i+1, axis]+.65*u[i, axis]
    def interpolate(x):
        start = .96*x[j]+.04*x[j+1]
        end = .96*x[j+1]+.04*x[j+2]
        a, b = np.minimum(f/.96, 1)[:, None], np.maximum((f-.96)/.04, 0)[:, None]
        return start*(1-a)+x[j+1]*(a-b)+end*b
    q, dq = interpolate(mid), interpolate(width)
    fac = np.maximum(0, (f-.21)/.79)
    for axis in (0, 4):
        q[:, axis] = mid[j+1, axis]*(1-fac)+mid[j+2, axis]*fac
    q = p[:5]+STEP*q
    dq *= STEP
    # The pre-cut waveform cannot be superseded while it rings. Future pulses
    # are bounded by their component peaks, including the first .21 read delay.
    wave = p[58:106].reshape(12, 4)
    span = wave[-1, 0]
    travel, onset = 0, -100.
    for i in range(cut):
        v = u[i, 1]-u[i-1, 1] if i else u[i, 1]-origin[1]
        if v*travel <= 0:
            if abs(travel) >= 4 and (i+.21-onset)*1000/30 >= span:
                onset = i+.21
                age = (j+f-onset)*1000/30
                for k in (1, 2, 3):
                    y = np.interp(age, wave[:, 0], wave[:, k], left=0, right=0)
                    q[:, k] += np.deg2rad(np.sign(travel)*p[106]*y)
            travel = 0
        travel += v
    possible = (j+f >= cut+.21) & ((j+f-onset)*1000/30 >= span-1.e-8)
    dq[possible, 1:4] += np.deg2rad(abs(p[106])*abs(wave[:, 1:]).max(0))
    # Signed sensitivities to normalized command deviations. One weight
    # column per uncertain pitch write, shared across all native samples.
    variation = np.zeros((len(j), 3, 3*(stop-cut)))
    for i in range(cut, stop):
        for k in range(3):
            impulse = np.zeros_like(mid)
            count = min(9, stop-i)
            impulse[i+2:i+2+count, k+1] = w[k, :count]*radius[i, k+1]
            variation[:, k, 3*(i-cut)+k] = STEP*interpolate(impulse)[:, k+1]
    assert np.all(abs(variation).sum(2) <= dq[:, 1:4]+1.e-12)
    return q, dq, variation


def rigid(p, q, dq, variation):
    """Exact midpoint pose. Bound longitudinal and vertical shifts by Taylor's theorem."""
    coeff = p[5:31].reshape(13, 2)
    assert np.all(coeff[:11, 1] == 0)
    yaw, roll = q[:, 0], q[:, 4]
    x = np.stack([np.cos(yaw), -np.sin(yaw), np.zeros(len(q))], axis=1)
    y = np.stack([np.sin(yaw), np.cos(yaw), np.zeros(len(q))], axis=1)
    z = np.array([0., 0., 1.])
    a, da = -q[:, 1:4].cumsum(1), dq[:, 1:4].cumsum(1)
    c = np.broadcast_to(coeff[5:11:2, 0], a.shape)
    d = np.broadcast_to(coeff[6:11:2, 0], a.shape).copy()
    l = np.outer(np.cos(roll), coeff[11])-np.outer(np.sin(roll), coeff[12])
    m = np.outer(np.sin(roll), coeff[11])+np.outer(np.cos(roll), coeff[12])
    d[:, 2] += m[:, 0]
    along = c*np.cos(a)-d*np.sin(a)
    up = c*np.sin(a)+d*np.cos(a)
    b = (coeff[:3, 0]+x*(l[:, :1]+coeff[3, 0]) + y*(along.sum(1, keepdims=True)+coeff[4, 0])
         + z*up.sum(1, keepdims=True))
    remainder = .5*(np.hypot(c, d)*da**2).sum(1)
    unknown = np.maximum(0., dq[:, 1:4]-abs(variation).sum(2))
    linear = []
    for derivative in (up, -along):
        grad = np.cumsum(derivative[:, ::-1], axis=1)[:, ::-1]
        residual = remainder+(abs(grad)*unknown).sum(1)
        linear.append((np.einsum('ij,ijk->ik', grad, variation), residual))
    n = x*l[:, 1:]+m[:, 1:]*(z*np.cos(a[:, 2:])-y*np.sin(a[:, 2:]))
    h = np.hypot(n[:, 0], n[:, 2])
    length = np.linalg.norm(n, axis=1)
    err = abs(m[:, 1])*da[:, 2]
    assert (h > err).all()
    # The tilt rotates n toward (-ny*nx/h, h, -ny*nz/h). Normalizing the xz
    # pair costs at most 1/min(h) in norm. The full normal has fixed length.
    perp = n*(-n[:, 1]/h)[:, None]
    perp[:, 1] = h
    co, si = np.cos(p[108]), np.sin(p[108])
    dn = err*(abs(co)+abs(si)*(1+length/(h-err)))
    return b, linear, y, co*n+si*perp, dn


def modes(p, dt):
    """Exact affine map from the sequence of base heights to tip flex."""
    n = len(dt)
    offset, kernel = np.zeros(n), np.zeros((n, n))
    for w, d, gain, x, v in p[128:138].reshape(2, 5):
        state = np.array([x, v])
        matrix = np.zeros((2, n))
        for i, step in enumerate(dt):
            decay = np.exp(-d*step)
            c, s = decay*np.cos(w*step), decay*np.sin(w*step)/w
            A = np.array([[c+d*s, s], [-s*(w*w+d*d), c-d*s]])
            h = np.array([-s, 1-c+d*s])/step
            state = A @ state
            matrix = A @ matrix
            matrix[:, i] += h
            if i:
                matrix[:, i-1] -= h
            else:
                state -= h*p[127]
            offset[i] += gain*state[0]
            kernel[i] += gain*matrix[0]
    return offset, kernel


def enclosure(r, point, vary, signs=None):
    p, stop = np.array(r['params']), r['stop']
    u = np.asarray(r['tape'][:stop])
    times, age, ball = free_ball(p, r['actual']['contacts'][1], point, stop)
    box = angles(p, u, r['cuts']['two+0'] if vary else stop, r['accel'], r['caps'], signs)
    if box is None:
        return None
    q, dq, variation = box
    b, ((Y, ey), (Z, ez)), axis, normal, dn = rigid(p, q, dq, variation)
    db, dz = abs(Y).sum(1)+ey, abs(Z).sum(1)+ez
    zero = rigid(p, p[None, :5], np.zeros((1, 5)), np.zeros((1, 3, 0)))[0]
    b -= zero
    offset, kernel = modes(p, clock(stop)[2])
    flex = offset+kernel @ b[:, 2]
    rel = ball-b
    length = np.linalg.norm(normal, axis=1)
    gap = (rel*normal).sum(1)-flex*length**2-.026
    # Allow all signs. Pitch alone changes the horizontal center along y.
    delta = np.hypot(db, dz)
    ny, nz = (normal*axis).sum(1), normal[:, 2]
    G = Y*ny[:, None]+Z*nz[:, None]+(kernel @ Z)*length[:, None]**2
    eg = abs(ny)*ey+abs(nz)*ez+(abs(kernel) @ ez)*length**2
    dg = abs(G).sum(1)+eg+(np.linalg.norm(rel, axis=1)+delta)*dn+TOL
    # The component in the disk plane is independent of motion along its normal.
    # For ray angle theta from vertical, project along the horizontal separation.
    sine = np.minimum(1., (np.linalg.norm(normal[:, :2], axis=1)+dn)/length)
    horiz = np.maximum(0, np.linalg.norm(rel[:, :2], axis=1)-db)
    lower = np.maximum(0., np.sqrt(1-sine**2)*horiz-sine*(abs(rel[:, 2])+dz)-TOL)
    live = (age >= .045-TOL) & (times <= r['deadline']+TOL)
    candidate = live & (gap <= dg) & np.roll(gap >= -dg, 1)
    actual = r['actual']
    event = actual['contacts'][2] if len(actual['contacts']) > 2 else actual['miss']
    i = np.argmin(abs(times-event['time']))
    if signs is None:
        assert abs(times[i]-event['time']) < 1.e-10 and candidate[i] and lower[i] <= event['radius']
    if not candidate.any():
        return None
    if not vary:
        delta = rel[i]-flex[i]*normal[i]
        radius = np.linalg.norm(delta-normal[i]*np.dot(delta, normal[i]))
        assert gap[i] < 0 <= gap[i-1] and abs(radius-event['radius']) < 1.e-8
        return float(abs(radius-event['radius']))
    return dict(lower=float(lower[candidate].min()), actual=event['radius'],
                first=float(times[candidate].min()), last=float(times[candidate].max()),
                samples=int(candidate.sum()))


def main():
    file = ROOT/'results.json.gz'
    files = [file, Path(__file__), Path(audit.__file__), ROOT/'GEOMETRY.md', fork.sim.CPP, fork.CONTACT]
    records = []
    with positions() as position:
        for r in json.loads(gzip.decompress(file.read_bytes()))['rows']:
            if 'two+0' not in r['cuts']:
                continue
            point = position(r)
            error = enclosure(r, point, False)
            result = enclosure(r, point, True)
            if result['lower'] <= .076 < result['actual']:
                octants = [enclosure(r, point, True, signs) for signs in product([0, 1], repeat=3)]
                result['octants'] = [x['lower'] if x else None for x in octants]
                result['singleBox'] = result['lower']
                result['lower'] = max(result['lower'], min(x['lower'] for x in octants if x))
            records.append(dict(seed=r['seed'], error=error, **result))
            print(r['seed'], round(result['actual']*1000, 1), round(result['lower']*1000, 1))
    with (ROOT/'geometry.json').open('x') as f:
        json.dump(dict(rows=records, pins=pins(files), cpu=cpu_time()), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
