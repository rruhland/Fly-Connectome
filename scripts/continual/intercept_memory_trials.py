"""CL908. Compare the distilled motor and controls on identical arrivals."""
from hashlib import sha256
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import intercept_memory as memory, intercept_practice as practice, motion_attention
from .free_intercept_trials import teacher, cuts, engine, load, digest, worker, record
from .intercept_practice import ROOT


def training(files):
    samples, excluded, cpu = [], None, 0.
    for j in range(4):
        path = ROOT/f'train-{j}.npz'
        meta = load(path.with_suffix('.json'), files)
        files.add(path)
        if excluded is None:
            excluded = set(meta['ids'])
        assert excluded == set(meta['ids'])
        cpu += meta['cpu']
        with np.load(path) as d:
            assert len(d['keys']) == meta['n'] and meta['n'] % 8 == 0
            samples.append(tuple(d[k] for k in ('keys', 'coordinates', 'rates')))
    return tuple(map(np.vstack, zip(*samples))), excluded, cpu


def stamp(tape):
    return sha256(np.ascontiguousarray(tape).tobytes()).hexdigest()


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md', Path(__file__), long.C.L.F.CPP}
    files.update(Path(o.__file__) for o in (memory, motion_attention, practice, practice.fit, teacher,
        engine, worker, cuts, cuts.recorder, cuts.revise, cuts.live, engine.access, engine.access.stand,
        engine.native, advance, advance.a, t, t.A, long, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E))
    bank, excluded, _ = training(files)
    old = load(practice.fit.ROOT/f'case-{slot}.json.gz', files)['rows']
    a, hand, sim, stock, guard = engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a), patch.object(advance, 'LEAD', 14):
            for base, (s, p, tick, j, r, h) in zip(old, cuts.cases(slot, files), strict=True):
                uid = p['card']['id']
                assert uid not in excluded and (uid, j) == (base['id'], base['leg'])
                engine.access.relocate(a, s, hand, long, np.zeros(3))
                assert not guard.violations(a.data, update=False) and not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                row = dict(id=uid, leg=j, original=base['original'], game=base['game'])
                batch = np.stack([memory.read(bank, np.array(r['choice']['f']), np.array(h['ref']),
                                              hand.limits, k) for k in memory.ROLES])
                assert np.max(abs(batch)) <= .8
                with engine.native.source.surface(a, sim, engine.LEVELS['regular']):
                    outputs = []
                    for dz in teacher.CHECKS:
                        case = cut if not dz else t.A.shifted(a, cut, dz)
                        out, _ = advance.extended(a, sim, case, False, batch)
                        outputs.append(out)
                    for i, key in enumerate(memory.ROLES):
                        values = [{k: out[k][i:i+1] for k in ('legal', 'approach')} for out in outputs]
                        row[key] = dict(record(values[0], batch[i]), stamp=stamp(batch[i]),
                            wins=[bool(v['legal'][0]) for v in values],
                            contacts=[bool(v['approach'][0, 18] == 1) for v in values])
                rows.append(row)
    finally:
        a.close()
        stock.close()
    print(slot, len(rows), [sum(r[k]['legal'] for r in rows) for k in memory.ROLES], flush=True)
    worker._write(ROOT/f'case-{slot}.json.gz', dict(rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run(int(sys.argv[1]))
