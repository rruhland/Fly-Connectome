"""CL919. Relax horizontal placement for a geometrically difficult stroke."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import stroke_attribution as study
from .stroke_attribution import states, worker, load, digest, practice, engine, memory

fit = practice.fit
CENTER = fit.residual
ROOT = Path('artifacts/cl919_landing_freedom')
BOX = np.array([.50, .36])


def region_error(e, z):
    # For a fixed flight duration, displacement is linear in initial
    # horizontal velocity. Minimize squared velocity error plus a small
    # quadratic penalty on the chosen landing offset inside the box.
    duration = .69+.19*z[:, 11:12]
    scale = .37*(-np.expm1(-.54*duration)/.54)
    delta = np.clip(e*scale/(1.+(.35*scale/BOX)**2), -BOX, BOX)
    return e-delta/scale, .35*delta/BOX


def region(z, *args):
    e = CENTER(z, *args)
    e[:, 4:6], bias = region_error(e[:, 4:6], z)
    return np.column_stack([e, bias])


def offset(arm, shift, origin, r):
    f = np.array(r['f'])
    code = np.array(r['code'])
    z = np.zeros((1, 12))
    z[0, 10] = code[10]/6
    x = fit.target(f, z)[0][0]
    pose = arm.pose(origin+code[:5])[0]
    gap = x-pose[:3]-shift
    n = pose[3:]
    return float(np.linalg.norm(gap-n*(gap@n)))


def trial(arm, shift, initial, cap, f, limits):
    with patch.object(fit, 'residual', region):
        z, cost = fit.solve(arm, shift, initial, cap, f, limits)
    e = CENTER(z[None], arm, shift, initial, cap, f, limits)
    _, bias = region_error(e[:, 4:6], z[None])
    tape = fit.rates(z[None], initial, cap, 60*f[2], limits)[0]
    return np.clip(tape, -.8, .8), dict(cost=cost, z=z.tolist(), target=(bias[0]*BOX/.35).tolist(),
                                      radius=float(np.linalg.norm(e[0, 1:4])*.037))


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md', Path(__file__), long.C.L.F.CPP, body.MODEL, engine.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (study, states, states.capture, memory, practice, fit, engine,
        worker, engine.access, engine.access.stand, engine.native, advance, advance.a, t, t.A,
        long, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E, body))
    cap = fit.speeds(load(fit.PRACTICE, files)['games'])
    arm, shift = body.Arm(), engine.load_shift()
    old = load(states.ROOT/f'case-{slot}.json.gz', files)['rows']
    a, hand, sim, stock, guard = engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a), patch.object(advance, 'LEAD', 14):
            for b, (s, p, tick, j, r, h) in zip(old, states.cases(slot, files), strict=True):
                assert (b['id'], b['leg'], b['f']) == (p['card']['id'], j, r['choice']['f'])
                initial = np.array(h['ref'])
                dist = offset(arm, shift, initial, b)
                row = dict(id=b['id'], leg=j, game=b['game'], offset=dist)
                rows.append(row)
                if b['length'] <= 4 or dist <= .055:
                    continue
                engine.access.relocate(a, s, hand, long, np.zeros(3))
                assert not guard.violations(a.data, update=False) and not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                f = np.array(b['f'])
                params = (arm, shift, initial, cap, f, hand.limits[:, :5])
                alt, info = trial(*params)
                z, _ = fit.solve(*params)
                u = np.clip(fit.rates(z[None], initial, cap, 60*f[2], params[-1])[0], -.8, .8)
                row.update(info, center=float(np.linalg.norm(CENTER(z[None], *params)[0, 1:4])*.037),
                           wins=[], contacts=[], stamp=study.prior.stamp(alt))
                with engine.native.source.surface(a, sim, engine.LEVELS['regular']):
                    for k, dz in enumerate((0., -.001, .001)):
                        case = cut if not dz else t.A.shifted(a, cut, dz)
                        out, _ = advance.extended(a, sim, case, False, np.stack([u, alt]))
                        assert bool(out['legal'][0]) == b['wins'][k][3]
                        row['wins'].append(bool(out['legal'][1]))
                        row['contacts'].append(bool(out['approach'][1, 18] == 1))
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz', dict(rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))
    print(slot, len(rows), sum('wins' in r for r in rows), flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]))
