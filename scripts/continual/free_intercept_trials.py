"""CL907. Offline matched native trials. No policy rollout."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import free_intercept as fit, edge_teacher as teacher
from .edge_teacher import worker, engine, cuts, digest
from .flight_lessons_score import load

ROOT = fit.ROOT


def record(out, tape):
    return dict(legal=bool(out['legal'][0]), contact=bool(out['approach'][0, 18] == 1),
                variation=float(abs(np.diff(tape, axis=0)).sum()),
                turns=int((tape[1:]*tape[:-1]<-1.e-5).sum()))


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md', Path(__file__), long.C.L.F.CPP, body.MODEL, engine.forecast.optics.gap.DATA}
    files.update(Path(o.__file__) for o in (fit, teacher, engine, worker, cuts, cuts.recorder,
        cuts.revise, cuts.live, engine.access, engine.access.stand, engine.native, advance, advance.a,
        t, t.A, long, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E, body))
    practice = load(fit.PRACTICE, files)['games']
    excluded = {p['card']['id'] for g in practice for p in g['points']}
    cap = fit.speeds(practice)
    train = worker.training(files)
    arm, shift = body.Arm(), engine.load_shift()
    a, hand, sim, stock, guard = engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a), patch.object(advance, 'LEAD', 14):
            for s, p, tick, j, r, h in cuts.cases(slot, files):
                uid = p['card']['id']
                assert uid not in excluded
                engine.access.relocate(a, s, hand, long, np.zeros(3))
                assert not guard.violations(a.data, update=False) and not s['received'] and not s['latch']
                original = cuts.command(train, p, tick, r)
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                row = dict(id=uid, leg=j, slot=slot, game=int(s['index'][0]))
                limits = hand.limits[:, :5]
                initial = np.array(h['ref'][:5])
                f = np.array(r['choice']['f'])
                batch = [original]
                for role, speed in (('interface', .8*limits[0]), ('learned', cap)):
                    z, cost = fit.solve(arm, shift, initial, speed, f, limits)
                    tape = fit.rates(z[None], initial, speed, 60*f[2], limits)[0]
                    assert np.max(abs(tape)) <= .8+1.e-12
                    batch.append(np.clip(tape, -.8, .8))
                    row[role] = dict(z=z.tolist(), cost=cost)
                with engine.native.source.surface(a, sim, engine.LEVELS['regular']):
                    outputs = []
                    for dz in teacher.CHECKS:
                        case = cut if not dz else t.A.shifted(a, cut, dz)
                        out, _ = advance.extended(a, sim, case, False, np.stack(batch))
                        outputs.append(out)
                    for i, key in enumerate(('original', 'interface', 'learned')):
                        info = row.setdefault(key, {})
                        values = [{k: out[k][i:i+1] for k in ('legal', 'approach')} for out in outputs]
                        info.update(record(values[0], batch[i]))
                        info['wins'] = [bool(v['legal'][0]) for v in values]
                        info['contacts'] = [bool(v['approach'][0, 18] == 1) for v in values]
                    shot = p['placements']['delivered'][j]
                    assert row['original']['legal'] == shot['near_landed']
                    assert row['original']['contact'] == (shot['near_contact'] is not None)
                rows.append(row)
                print(slot, uid, j, *[sum(row[k]['wins']) for k in ('original', 'interface', 'learned')], flush=True)
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz', dict(rows=rows, cap=cap.tolist(), cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run(int(sys.argv[1]))
