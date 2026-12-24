"""CL945. Spread the missing displacement before the contact velocity transition."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import phase_memory_trials as practice, timing_transfer as prior
from .timing_transfer import drive, engine, states, load, worker, digest

ROOT = Path('artifacts/cl945_smooth_phase')
ROLES = ('original', 'cubic', 'plateau')


def adjust(tape, shift, clock):
    if not shift:
        return tape.copy()
    out = tape.copy()
    out[6:] = np.pad(tape[6+shift:], ((0, shift), (0, 0)))
    end = int(np.clip(np.floor(clock)-shift-4, 10, len(tape)-shift))
    k = np.arange(end-6)+.5
    ramp = np.minimum(1., np.minimum(k, len(k)-k)/3.)
    out[6:end] += (ramp/ramp.sum())[:, None]*tape[6:6+shift].sum(0)
    return np.clip(out, -.8, .8)


def measure(q, batch, n):
    v = np.diff(q[:, :n+1], axis=1)*60.
    jerk = np.diff(v, n=2, axis=1)*3600.
    speed = np.linalg.norm(v, axis=(1, 2))
    assert np.isfinite(speed).all() and speed.min() > 0.
    turns = (v[:, 1:]*v[:, :-1] < 0.) & (np.minimum(abs(v[:, 1:]), abs(v[:, :-1])) > .06)
    return dict(variation=abs(np.diff(batch, axis=1, prepend=0., append=0.)).sum((1, 2)).tolist(),
                peak=np.linalg.norm(jerk, axis=2).max(1).tolist(), turns=turns.sum((1, 2)).tolist(),
                ratio=(np.linalg.norm(jerk, axis=(1, 2))/speed).tolist())


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md', Path(__file__), long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (prior, practice, drive, drive.native, drive.advance,
        drive.advance.a, states, states.capture, engine, worker, engine.access, engine.access.stand,
        engine.native, t, t.A, long, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E))
    rows = load(practice.ROOT/f'case-{slot}.json.gz', files)['rows']
    old = {(r['id'], r['leg']): r for r in rows}
    all_rows = sorted([r for i in range(4) for r in load(practice.ROOT/f'case-{i}.json.gz', files)['rows']],
                      key=lambda r: (r['game'], r['leg']))
    picks = load(practice.ROOT/'results.json', files)['switch']['choices']['carry']
    actions = {(r['id'], r['leg']): p for r, p in zip(all_rows, picks, strict=True)}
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
                tape = np.array(b['tape'])
                clock = r['clock']
                issued = prior.choices(tape)
                with engine.native.source.surface(a, sim, engine.LEVELS['regular']):
                    for i, (factor, lag) in enumerate(practice.BODIES):
                        shift = actions[key][i]
                        batch = np.stack((tape, issued[shift], adjust(tape, shift, clock)))
                        assert np.all(batch[:, :6] == tape[:6]) and abs(batch).max() <= .8
                        unique, inverse = np.unique(batch, axis=0, return_inverse=True)
                        inv = inverse.ravel()
                        saved = []

                        def capture(*args, **kwargs):
                            q, res = execute(*args, **kwargs)
                            saved.append(q)
                            return q, res

                        with patch.object(drive.native, 'execute', capture):
                            prefix, approach, y = drive.evaluate(t, long, a, sim, hand, s, 14,
                                                                drive.deliver(unique, lag), factor)
                        np.testing.assert_array_equal(prefix[:, :7], np.tile(b['q'][i], (len(unique), 1, 1)))
                        np.testing.assert_array_equal(y[inv[:2]], np.array(b['outcome'][i])[[0, shift]])
                        q = saved[0][inv]
                        q[:, 0] = s['q'][:5]
                        near = approach[approach[:, 18] == 1, 0]*60.
                        desired = int(np.floor(min([clock, 46., *near])))
                        # The native referee can end an attempt before the cue
                        # clock. Measure only the common finite prefix.
                        good = np.isfinite(q).all(axis=(0, 2))
                        n = min(desired, int(good.cumprod().sum())-1)
                        assert n > 6
                        records.append(dict(game=b['game'], leg=j, id=key[0], body=i, shift=shift,
                            clock=clock, n=n, desired=desired, wins=y[inv].tolist(), **measure(q, batch, n)))
                if j == p['offers']-1:
                    print(slot, key, len(records), flush=True)
            assert not old
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz', dict(rows=records, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run(int(sys.argv[1]))
