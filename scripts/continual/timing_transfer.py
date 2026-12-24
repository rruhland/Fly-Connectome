"""CL943. Replay the new direct motor with slowly advanced joint references."""
import os
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import stroke_attribution as study, drive_switch as drive
from .stroke_attribution import prior, states, engine, worker, load, digest

ROOT = Path('artifacts/cl943_timing_transfer')
BODIES = ((1., 0), (.8, 0), (1., 2), (.8, 2))


def choices(tape):
    k = np.arange(len(tape)+1)
    s = np.clip((k-6)/8., 0., 1.)
    phase = s*s*(3.-2.*s)
    position = np.vstack((np.zeros(5), np.cumsum(tape, axis=0)))
    choices = [tape]
    for lead in (1, 2, 3):
        path = np.column_stack([np.interp(k+lead*phase, k, p) for p in position.T])
        u = np.clip(np.diff(path, axis=0), -.8, .8)
        u[:6] = tape[:6]
        choices.append(u)
    return np.stack(choices)


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md', Path(__file__), long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (study, study.memory, drive, drive.native, drive.advance,
        drive.advance.a, prior, states, states.capture, states.source.revise, engine, worker, engine.access,
        engine.access.stand, engine.native, t, t.A, long, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E))
    bank, excluded, _ = prior.training(files)
    old = load(states.ROOT/f'case-{slot}.json.gz', files)['rows']
    a, hand, sim, stock, guard = engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a):
            for b, (s, p, tick, j, r, h) in zip(old, states.cases(slot, files), strict=True):
                if b['game'] < 24:
                    continue
                uid = p['card']['id']
                assert uid not in excluded and (uid, j) == (b['id'], b['leg'])
                engine.access.relocate(a, s, hand, long, np.zeros(3))
                assert not guard.violations(a.data, update=False) and not s['received'] and not s['latch']
                ref = np.array(h['ref'][:5])
                tape = study.replay(bank, np.array(b['f']), ref, hand.limits, r['revision'])
                n = min(46, len(p['actions'])-tick, r.get('recovery', tick+46)-tick)
                assert n >= 6
                np.testing.assert_array_equal(tape[:n], np.asarray(p['actions'][tick:tick+n])[:, :5])
                batch = choices(tape)
                outcomes, encoders = [], []
                with engine.native.source.surface(a, sim, engine.LEVELS['regular']):
                    for factor, lag in BODIES:
                        q, approach, y = drive.evaluate(t, long, a, sim, hand, s, 14, drive.deliver(batch, lag), factor)
                        np.testing.assert_array_equal(q[:, :7], np.repeat(q[:1, :7], 4, axis=0))
                        assert np.isfinite(q[:, :7]).all()
                        if factor == 1. and not lag:
                            assert (approach[0, 18] == 1) == b['contact'][0]
                            assert y[0, 0] == b['wins'][0][0] and y[0].all() == all(w[0] for w in b['wins'])
                        outcomes.append(y.tolist())
                        encoders.append(q[0, :7].tolist())
                rows.append(dict(game=b['game']-24, id=uid, leg=j, ref=ref.tolist(), tape=tape.tolist(),
                    q=encoders, outcome=outcomes, stamp=prior.stamp(batch),
                    variation=abs(np.diff(batch, axis=1, prepend=0., append=0.)).sum((1, 2)).tolist()))
                if j == p['offers']-1:
                    print(slot, uid, len(rows), flush=True)
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz', dict(rows=rows, limits=hand.limits.tolist(),
        cpu=process_time()-start, pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run(int(sys.argv[1]))
