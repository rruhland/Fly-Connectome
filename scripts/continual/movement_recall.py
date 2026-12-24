"""CL920. Counterfactual outcomes from an older direct movement memory."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import landing_freedom as prior, motion_attention as motor
from .landing_freedom import states, worker, load, digest, study, engine

ROOT = Path('artifacts/cl920_movement_recall')
ROLES = ('current', 'left', 'middle', 'right', 'blend_left', 'blend_middle', 'blend_right')


def moves(train, u, f):
    old = [motor.recall(*train, np.r_[f, side], 'small') for side in (-1, 0, 1)]
    return np.stack([u, *old, *[.5*(v+u) for v in old]])


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    start = process_time()
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md', Path(__file__), long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (prior, study, states, states.capture, motor, study.memory, worker,
        engine, engine.access, engine.access.stand, engine.native, advance, advance.a, t, t.A,
        long, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E))
    bank, excluded, _ = study.prior.training(files)
    train = worker.training(files)
    ids = set(states.source.base.fit.load(files)[0][:, 0])
    old = load(states.ROOT/f'case-{slot}.json.gz', files)['rows']
    edge = load(prior.ROOT/f'case-{slot}.json.gz', files)['rows']
    a, hand, sim, stock, guard = engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a), patch.object(advance, 'LEAD', 14):
            for b, v, (s, p, tick, j, r, h) in zip(old, edge, states.cases(slot, files), strict=True):
                assert b['id'] == v['id'] == p['card']['id'] and b['leg'] == v['leg'] == j
                assert b['id'] not in ids and b['id'] not in excluded
                if b['length'] <= 4 or v['offset'] <= .055:
                    continue
                engine.access.relocate(a, s, hand, long, np.zeros(3))
                assert not guard.violations(a.data, update=False) and not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                f = np.array(b['f'])
                u = study.memory.read(bank, f, np.array(h['ref']), hand.limits)
                batch = moves(train, u, f)
                row = dict(id=b['id'], game=b['game'], leg=j, f=b['f'], wins=[], contacts=[],
                           variation=abs(np.diff(batch, axis=1)).sum((1, 2)).tolist(), stamp=study.prior.stamp(batch))
                with engine.native.source.surface(a, sim, engine.LEVELS['regular']):
                    for k, dz in enumerate((0., -.001, .001)):
                        case = cut if not dz else t.A.shifted(a, cut, dz)
                        out, _ = advance.extended(a, sim, case, False, batch)
                        assert bool(out['legal'][0]) == b['wins'][k][0]
                        row['wins'].append(out['legal'].astype(bool).tolist())
                        row['contacts'].append((out['approach'][:, 18] == 1).tolist())
                rows.append(row)
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz', dict(rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))
    print(slot, len(rows), flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]))
