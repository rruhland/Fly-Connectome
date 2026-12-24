"""CL910. Test whether motor evidence from one approach informs the next."""
from pathlib import Path
import os
import sys
from time import process_time

import numpy as np

from . import drive_switch as drive, intercept_memory_trials as prior
from .intercept_memory_trials import practice, memory, worker, engine, cuts, digest, load

ROOT = Path('artifacts/cl910_travel_calibration')
SCALE = .70


def feature(q, u, stride):
    at = np.array([4, 8, 12])
    command = np.cumsum(u*stride, axis=0)[at-1]
    measured = q[at]-q[0]
    distance = np.linalg.norm(command, axis=1)
    return np.linalg.norm(command-measured, axis=1)/(.01+distance)


def make_bank(files):
    from scripts.experimental import tt1065_rotary_transfer as body
    files.update((body.MODEL, Path(body.__file__), engine.forecast.optics.gap.DATA, engine.motor.BANK))
    bank, excluded, _ = prior.training(files)
    nominal = tuple(v[::8] for v in bank)
    cap = practice.fit.speeds(load(practice.fit.PRACTICE, files)['games'])*SCALE
    _, examples = practice.examples(files)
    arm, shift = body.Arm(), engine.load_shift()
    limits = engine.motor.Motor(False).limits[:, :5]
    codes = []
    for i in range(4):
        for f, initial in examples[i::4]:
            np.testing.assert_array_equal(f, nominal[0][len(codes)])
            z, _ = practice.fit.solve(arm, shift, initial, cap, f, limits)
            t, q, _, v = practice.fit.endpoints(z[None], initial, cap, 60*f[2])
            codes.append(np.r_[q[0]-initial, v[0], t[0, 0]-60*f[2]])
    assert len(codes) == len(nominal[0])
    return [nominal, (nominal[0], np.stack(codes), None)], excluded


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    start = process_time()
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    files = {Path(__file__), ROOT/'PROTOCOL.md', long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (drive, drive.native, drive.advance, drive.advance.a, prior,
        practice, practice.fit, memory, engine, cuts, cuts.recorder, engine.access, engine.access.stand,
        long, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E, t, t.A))
    banks, excluded = make_bank(files)
    baseline = load(prior.ROOT/f'case-{slot}.json.gz', files)['rows']
    arena, hand, sim, stock, guard = engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for b, (s, p, tick, j, r, h) in zip(baseline, cuts.cases(slot, files), strict=True):
                assert b['id'] == p['card']['id'] and b['leg'] == j and b['id'] not in excluded
                engine.access.relocate(arena, s, hand, long, np.zeros(3))
                assert not guard.violations(arena.data, update=False)
                f, ref = np.array(r['choice']['f']), np.array(h['ref'])
                u = np.stack([memory.read(bank, f, ref, hand.limits) for bank in banks])
                assert prior.stamp(u[0]) == b['sparse']['stamp']
                row = dict(id=b['id'], game=b['game'], leg=j, x=[], wins=[], hit=[], q=[],
                           stride=hand.limits[0, :5].tolist(), u=u[:, :12].tolist())
                for factor in (1., SCALE):
                    q, approach, y = drive.evaluate(t, long, arena, sim, hand, s, 14, u, factor)
                    assert np.isfinite(q).all()
                    x = [feature(qq, uu, hand.limits[0, :5]).tolist() for qq, uu in zip(q, u, strict=True)]
                    row['x'].append(x)
                    row['q'].append(q.tolist())
                    row['hit'].append((approach[:, 18] == 1).tolist())
                    row['wins'].append([[bool(v[0]), bool(v.all())] for v in y])
                assert row['wins'][0][0] == [b['sparse']['legal'], all(b['sparse']['wins'][:3])]
                rows.append(row)
    finally:
        arena.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz', dict(rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))
    print(slot, len(rows), flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]))
