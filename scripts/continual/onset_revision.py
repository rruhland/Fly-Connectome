"""CL913. Use measured onset to redirect the current motion."""
import os
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import travel_calibration as study, onset_model as onset
from .travel_calibration import worker, engine, cuts, digest, load, drive, memory

ROOT = Path('artifacts/cl913_onset_revision')


def blend(original, revised):
    # Keep the two executed controls and blend the next six. Make the
    # integrated reference agree at the end unless a rate bound intervenes.
    a = np.arange(1, 7)[:, None]/7.
    w = a*a*(3.-2.*a)
    tape = revised.copy()
    tape[:2] = original[:2]
    tape[2:8] = (1.-w)*original[2:8] + w*revised[2:8]
    pulse = a*(1.-a)
    tape[2:8] += pulse/pulse.sum() * (revised[:8]-tape[:8]).sum(0)
    return np.clip(tape, -.8, .8)


def select(model, u, q, stride):
    return int(onset.losses(model, u[0]*stride, q[:3], True).argmin())


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    start = process_time()
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    files = {Path(__file__), ROOT/'PROTOCOL.md', long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (study, onset, drive, drive.native, drive.advance, drive.advance.a,
        study.prior, study.practice, study.practice.fit, memory, engine, cuts, cuts.recorder, engine.access,
        engine.access.stand, long, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E, t, t.A))
    model = np.array(load(onset.ROOT/'results.json', files)['runs']['count']['weights'])
    banks, excluded = study.make_bank(files)
    baseline = load(study.ROOT/f'case-{slot}.json.gz', files)['rows']
    arena, hand, sim, stock, guard = engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for b, (s, p, tick, j, r, h) in zip(baseline, cuts.cases(slot, files), strict=True):
                assert b['id'] == p['card']['id'] and b['leg'] == j and b['id'] not in excluded
                if b['game'] < 8:
                    continue
                engine.access.relocate(arena, s, hand, long, np.zeros(3))
                assert not guard.violations(arena.data, update=False)
                f, ref = np.array(r['choice']['f']), np.array(h['ref'])
                original, alternate = [memory.read(bank, f, ref, hand.limits) for bank in banks]
                u = np.stack([original, blend(original, alternate)])
                np.testing.assert_array_equal(u[:, :2], np.array([original[:2]]*2))
                for k, factor in enumerate((1., study.SCALE)):
                    q, approach, y = drive.evaluate(t, long, arena, sim, hand, s, 14, u, factor)
                    np.testing.assert_array_equal(q[0], b['q'][k][0])
                    np.testing.assert_array_equal(q[0, :3], q[1, :3])
                    assert [bool(y[0, 0]), bool(y[0].all())] == b['wins'][k][0]
                    action = select(model, u[0], q[0], hand.limits[0, :5])
                    rows.append(dict(game=b['game'], id=b['id'], leg=j, weak=k, pick=action,
                        wins=[[bool(w[0]), bool(w.all())] for w in y], reduced=b['wins'][k][1],
                        variation=np.abs(np.diff(u, axis=1)).sum((1, 2)).tolist(),
                        peak=np.abs(np.diff(u, axis=1)).max((1, 2)).tolist()))
    finally:
        arena.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz', dict(rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))
    print(slot, len(rows), flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]))
