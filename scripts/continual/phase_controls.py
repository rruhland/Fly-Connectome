"""CL946. Native smooth phase controls for all stored decision rules."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import smooth_phase as job
from .smooth_phase import practice, drive, engine, states, worker, load, digest

ROOT = Path('artifacts/cl946_phase_controls')


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md', Path(__file__), long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (job, practice, drive, drive.native, drive.advance,
        drive.advance.a, states, states.capture, engine, worker, engine.access, engine.access.stand,
        engine.native, t, t.A, long, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E))
    old = {(r['id'], r['leg']): r for r in load(practice.ROOT/f'case-{slot}.json.gz', files)['rows']}
    known = {(r['id'], r['leg'], r['body']): r for r in load(job.ROOT/f'case-{slot}.json.gz', files)['rows']}
    a, hand, sim, stock, guard = engine.access.setup(t, core, np.zeros(3))
    records = []
    execute = drive.native.execute
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a):
            for s, p, tick, j, r, h in states.cases(slot, files):
                key = p['card']['id'], j
                if key not in old:
                    continue
                b = old.pop(key)
                engine.access.relocate(a, s, hand, long, np.zeros(3))
                assert not guard.violations(a.data, update=False) and not s['received'] and not s['latch']
                tape, clock = np.array(b['tape']), r['clock']
                batch = np.stack([job.adjust(tape, shift, clock) for shift in range(4)])
                assert np.all(batch[:, :6] == tape[:6]) and abs(batch).max() <= .8
                with engine.native.source.surface(a, sim, engine.LEVELS['regular']):
                    for i, (factor, lag) in enumerate(practice.BODIES):
                        saved = []
                        def capture(*args, **kwargs):
                            q, res = execute(*args, **kwargs)
                            saved.append(q)
                            return q, res
                        with patch.object(drive.native, 'execute', capture):
                            prefix, approach, y = drive.evaluate(t, long, a, sim, hand, s, 14,
                                                                drive.deliver(batch, lag), factor)
                        np.testing.assert_array_equal(prefix[:, :7], np.tile(b['q'][i], (4, 1, 1)))
                        ref = known.pop((*key, i))
                        np.testing.assert_array_equal(y[[0, ref['shift']]], np.array(ref['wins'])[[0, 2]])
                        q, = saved
                        q[:, 0] = s['q'][:5]
                        near = approach[approach[:, 18] == 1, 0]*60.
                        desired = int(np.floor(min([clock, 46., *near])))
                        good = np.isfinite(q).all(axis=(0, 2))
                        n = min(desired, int(good.cumprod().sum())-1)
                        assert n > 6
                        records.append(dict(game=b['game'], leg=j, id=key[0], body=i, n=n, desired=desired,
                                            wins=y.tolist(), **job.measure(q, batch, n)))
                if j == p['offers']-1:
                    print(slot, key, len(records), flush=True)
            assert not old and not known
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz', dict(rows=records, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run(int(sys.argv[1]))
