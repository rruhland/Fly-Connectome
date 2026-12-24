"""CL939. Privileged high-ball teacher, with fixed times on the native path."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import reach_margin as reach, early_reach as clearance
from .reach_margin import contacts, load, digest, engine, worker
from .contact_location import job
from .motion_search import states, pace

ROOT = Path('artifacts/cl939_track_teacher')
N = 16
WINDOWS = ('early', 'usual')


def samples(track):
    valid = track[track[:, 2] >= -1.82]
    chunks = []
    for group in (valid[valid[:, 2] > -1.30], valid[valid[:, 2] <= -1.30]):
        assert len(group) >= N
        chunk = group[np.rint(np.linspace(0, len(group)-1, N)).astype(int)]
        chunks.extend([chunk, chunk])
    return np.vstack(chunks)


def straight(arm, shift, xyz, ref):
    c = arm.coef[:, 0]
    assert tuple(arm.sign) == (-1, -1)
    delta = xyz-c[:3]-shift
    pan = np.arctan2(delta[:, 0], delta[:, 1])
    reverse = (np.arange(len(pan))//N)%2 == 1
    pan += np.where(reverse, np.where(pan > 0., -np.pi, np.pi), 0.)
    sagittal = np.linalg.norm(delta[:, :2], axis=1)*np.where(reverse, -1., 1.)-c[4]
    tilt = np.arctan2(delta[:, 2], sagittal)
    first, second, last = np.arctan2(c[[6, 8, 10]], c[[5, 7, 9]])
    # Choose the closest roll that aligns one face with forward in the
    # plane perpendicular to the fully extended terminal link.
    angle = np.arctan2(arm.coef[12, 1], arm.coef[11, 1])
    roll = np.arctan2(-np.sin(tilt-last)*np.cos(pan), -np.sin(pan))-angle
    roll -= np.pi*np.rint((roll-ref[4])/np.pi)
    return np.column_stack((pan, first-tilt, np.full_like(pan, second-first),
                            np.full_like(pan, last-second), roll))


def solve(arm, shift, target, ref, cap, limits):
    step, lo, hi = limits[:, :5]
    clock = 60*target[:, :1]
    assert clock.min() > 7.
    straight_q = straight(arm, shift, target[:, 1:4], ref)

    def motion(z):
        u, v = z[:, :5]*(.8*step), z[:, 5:10]*cap
        times = np.repeat(clock, len(z)//len(clock), axis=0)
        return ref+(times-5.5)*u+4.*v, u, v

    def error(z):
        track = np.repeat(target, len(z)//len(clock), axis=0)
        x, incoming = track[:, 1:4], track[:, 4:7]
        q, u, v = motion(z)
        p, ahead = np.split(arm.pose(np.vstack([q, q+.01*v])), 2)
        direction = np.where(p[:, 4:5] < 0., -1., 1.)
        n = p[:, 3:]*direction
        center = p[:, :3]+shift
        gap = x-center
        depth = np.sum(gap*n, axis=1, keepdims=True)
        speed = (ahead-p)*6000.
        drive = np.sum(n*speed[:, :3]+gap*speed[:, 3:]*direction, axis=1, keepdims=True)
        out = .9*incoming+n*(1.89*drive-1.79*np.sum(incoming*n, axis=1, keepdims=True))
        dur = .69+.19*z[:, 10:]
        travel = -np.expm1(-.54*dur)/.54
        distance = np.array([0., .72, .78])-x
        distance[:, 2:3] += 9.81*(dur-travel)/.54
        goal = distance/travel
        poses = np.column_stack((q-4.*v, q+v))
        excess = poses-np.clip(poses, np.tile(lo, 2), np.tile(hi, 2))
        return np.column_stack(((depth-.026)/.003, (gap-depth*n)/.032, (out-goal)/.4,
                                excess/.005, clearance.sink(center, n)/.002, .25*z, .3*(u-v)/cap))

    z = np.zeros((len(target), 11))
    z[:, :5] = np.clip((np.clip(straight_q, lo, hi)-ref)/((clock-5.5)*.8*step), -1., 1.)
    eye = np.eye(11)
    damping = np.full((len(z), 1, 1), 2.)
    for _ in range(24):
        e = error(z)
        probes = (z[:, None]+.0001*eye).reshape(-1, 11)
        j = (error(probes).reshape(len(z), 11, -1)-e[:, None])/.0001
        step_z = np.linalg.solve(j@j.transpose(0, 2, 1)+damping*eye, j@e[:, :, None])[:, :, 0]
        trial = np.clip(z-step_z, -1., 1.)
        better = (error(trial)**2).sum(1) < (e**2).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better, .45, 5.)[:, None, None], .001, 1.e7)
    q, u, v = motion(z)
    return np.column_stack((q-ref, v, clock)), (error(z)**2).sum(1)


def tapes(code, lead, ref, limits):
    step, lo, hi = limits[:, :5]
    v, t = code[:, 5:10], code[:, 10:]
    u = (code[:, :5]-4.*v)/(t-5.5)
    k = np.arange(47+lead)[None, :]
    a, b, c = pace.ramp(k, 3.), pace.ramp(k-t+6., 4.), pace.ramp(k-t-1., 4.)
    path = ref+(a-b)[:, :, None]*u[:, None]+(b-c)[:, :, None]*v[:, None]
    return np.clip(np.diff(np.clip(path, lo, hi), axis=1)/step, -.8, .8)


def grade(rows):
    def report(k):
        sl = slice(2*N*k, 2*N*(k+1))
        costs = np.array([r['cost'][sl] for r in rows])
        best = costs.argmin(1)
        y = np.array([r['y'] for r in rows], float)[:, :, sl]
        legal = np.array([r['legal'] for r in rows])[:, :, sl]
        desired = y > -1.30 if k == 0 else y <= -1.30
        def counts(ok):
            return [int(ok.any(1).sum()), int(ok[np.arange(len(best)), best].sum())]
        return dict(hit=counts(np.isfinite(y[:, 0])), legal=counts(legal[:, 0]),
                    stable=counts(legal.all(1)), intended=counts((legal & desired).all(1)),
                    attempts=int(legal[:, 0].sum()), stable_attempts=int(legal.all(1).sum()))
    return {key: report(k) for k, key in enumerate(WINDOWS)}


def main():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body, tt29_partner_fast as native
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md', Path(__file__), Path(native.__file__).with_suffix('.cpp'),
             body.MODEL, engine.forecast.optics.gap.DATA, long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (states, states.capture, body, engine, engine.access,
        engine.access.stand, t, t.A, long, native, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E,
        worker, advance, advance.a, reach, clearance, pace, job.prior, job.effect_practice.flight))
    cap = np.array(load(job.effect_practice.flight.ROOT/'results.json', files)['cap'])
    marks = {(r['id'], r['leg']): r['touches'] for i in range(4)
             for r in load(contacts.ROOT/f'case-{i}.json.gz', files)['rows'] if r['height'] >= 1.1}
    arm, shift = body.Arm(), engine.load_shift()
    a, hand, sim, stock, guard = engine.access.setup(t, min(os.sched_getaffinity(0)), np.zeros(3))
    rows = []
    try:
        flight = native.NativeBallFlight(a)
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a):
            for slot in range(4):
                for s, p, tick, j, r, h in states.cases(slot, files):
                    uid = p['card']['id']
                    if (uid, j) not in marks:
                        continue
                    lead = r['tick']-tick
                    ref = np.array(h['ref'][:5])
                    engine.access.relocate(a, s, hand, long, np.zeros(3))
                    assert not guard.violations(a.data, update=False) and not s['received'] and not s['latch']
                    args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                    cut = long.P.cache._Cut(s['state'], False, args)
                    path = flight.path(a.ball, a.velocity, a.spin, 1, bounced=False, horizon=1.4)
                    m = reach.measure(arm, shift, path, marks.pop((uid, j)), 0)
                    assert all(e < 1.e-9 for e, _ in m['checks'])
                    target = samples(path)
                    code, cost = solve(arm, shift, target, ref, cap, hand.limits)
                    batch = tapes(code, lead, ref, hand.limits)
                    ys, wins = [], []
                    with engine.native.source.surface(a, sim, engine.LEVELS['regular']), \
                            patch.object(advance, 'LEAD', 14+lead):
                        for dz in (0., -.001, .001):
                            case = t.A.shifted(a, cut, dz) if dz else cut
                            result, before = advance.extended(a, sim, case, False, batch)
                            hit = result['approach'][:, 18] == 1
                            ys.append([float(y) if b else None for b, y in zip(hit, before[:, 1])])
                            wins.append(result['legal'].astype(bool).tolist())
                    rows.append(dict(id=uid, leg=j, lead=lead, ref=ref.tolist(), stamp=job.prior.stamp(batch),
                                     samples=target.tolist(), code=code.tolist(), cost=cost.tolist(), y=ys, legal=wins))
                    print(uid, grade(rows[-1:]), flush=True)
    finally:
        a.close()
        stock.close()
    assert len(rows) == 7 and not marks
    result = grade(rows)
    print(result)
    worker._write(ROOT/'results.json', dict(**result, rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
