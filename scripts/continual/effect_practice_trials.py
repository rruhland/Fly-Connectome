"""CL935. Independent native attempts for practicing and grading shared variations."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import effect_practice as learner, landing_freedom as earlier
from .effect_practice import ROOT, N
from .landing_freedom import study, states, engine, load, digest, worker


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md', Path(__file__), long.C.L.F.CPP, body.MODEL, engine.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (learner, learner.flight, learner.motor, study, study.prior,
        earlier, states, states.capture, engine, worker, engine.access, engine.access.stand, engine.native,
        advance, advance.a, t, t.A, long, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E, body))
    bank, excluded, _ = study.prior.training(files)
    old = load(states.ROOT/f'case-{slot}.json.gz', files)['rows']
    flags = load(earlier.ROOT/f'case-{slot}.json.gz', files)['rows']
    arm, shift = body.Arm(), engine.load_shift()
    a, hand, sim, stock, guard = engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a), patch.object(advance, 'LEAD', 14):
            for b, v, (s, p, tick, j, r, h) in zip(old, flags, states.cases(slot, files), strict=True):
                uid = p['card']['id']
                assert uid not in excluded and uid == b['id'] == v['id'] and j == b['leg'] == v['leg']
                if b['length'] <= 4 or v['offset'] <= .055:
                    continue
                engine.access.relocate(a, s, hand, long, np.zeros(3))
                assert not guard.violations(a.data, update=False) and not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                ref = np.array(h['ref'][:5])
                f = np.array(r['choice']['f'])
                idx, w = learner.motor.address(bank[0], f)
                code = w@bank[1][idx]
                np.testing.assert_array_equal(code, b['code'])
                distance, batch = learner.tapes(arm, shift, ref, code, f, hand.limits)
                assert abs(distance-v['offset']) < 1.e-9 and batch.shape == (2*N+1, 46, 5)
                assert abs(batch).max() <= .8
                with engine.native.source.surface(a, sim, engine.LEVELS['regular']):
                    result, _ = advance.extended(a, sim, cut, False, batch)
                    hit = result['approach'][:, 18] == 1
                    legal = result['legal'].astype(bool)
                    assert legal[0] == b['wins'][0][0] and hit[0] == b['contact'][0]
                    stable = legal.copy()
                    perturb = []
                    for k, dz in enumerate((-.001, .001), 1):
                        if legal.any():
                            shifted = t.A.shifted(a, cut, dz)
                            more, _ = advance.extended(a, sim, shifted, False, batch[legal])
                            wins = more['legal'].astype(bool)
                            stable[legal] &= wins
                            if legal[0]:
                                assert wins[0] == b['wins'][k][0]
                            perturb.append(wins.tolist())
                rows.append(dict(id=uid, game=b['game'], leg=j, f=f.tolist(), ref=ref.tolist(),
                    code=code.tolist(), offset=distance, hit=hit.tolist(), legal=legal.tolist(),
                    stable=stable.tolist(), perturb=perturb, stamp=study.prior.stamp(batch),
                    variation=abs(np.diff(batch, axis=1, prepend=0., append=0.)).sum((1, 2)).tolist()))
                print(slot, uid, j, legal[0], int(legal.sum()), int(stable.sum()), flush=True)
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz', dict(rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run(int(sys.argv[1]))
