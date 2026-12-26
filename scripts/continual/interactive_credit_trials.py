"""CL1493. Matched native reissues for a two-action outcome learner."""
from pathlib import Path
import json
import os
import sys
from unittest.mock import patch

import numpy as np

from . import approach_width as wide, interactive_credit_practice as practice
from .interactive_credit_practice import ROOT, prior

OUTPUT = ROOT/'branches.json'
ARMS = ('original', 'alternative')
DELAY = 2


def movements(key, ref, limits, keys, banks):
    """No received material bit, physics or teacher. Use only public input and practice."""
    idx, weights = wide.decoder.address(keys, key)
    return [wide.widened(weights@codes[idx], 60*key[2]-DELAY, ref, limits)[1:]
            for codes in banks]


def run():
    sys.setrecursionlimit(6000)
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    from . import intercept_memory_trials as study, feedback_forks as forks, racket_drive as rig
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as native
    files, _ = wide.sources()
    src = wide.ROOT/'results.json'
    assert prior.digest(src) == 'f50203be595393bfdfb054940d5fc4bc33f6b3e7cdb92013d20b578ec4f675e9'
    original = {(r['id'], r['leg']):r['arms']['six'] for r in json.loads(src.read_text())['rows']['2']}
    log = json.loads(practice.LOG.read_text())
    assert all(prior.digest(k) == v for k, v in log['pins'].items())
    files.update([src, Path(__file__), Path(wide.__file__), Path(rig.__file__),
                  Path(forks.__file__), practice.LOG, practice.COORDS, practice.PLAN])
    assert not OUTPUT.exists()
    engine = study.engine
    advance = engine.native.advance
    bank, excluded, _ = study.training(files)
    with np.load(practice.COORDS) as data:
        banks = [bank[1], data['coordinates']]
    assert banks[0].shape == banks[1].shape == (2216, 11)
    cases = [row for slot in range(4) for row in study.cuts.cases(slot, files)]
    cases.sort(key=lambda row: (int(row[0]['index'][0]), row[3]))
    assert len(cases) == len(original) == 93 and forks.H == 46
    rows = []
    arena, hand, sim, stock, guard = engine.access.setup(native, core, np.zeros(3))
    try:
        limits = hand.limits[:, :5]
        with native.L.P.S.C.NEAR.local.partner.enabled([]), native.L.P.T.course(arena):
            for state, point, _, leg, request, public in cases:
                if prior.cpu()+log['cpu'] >= 287:
                    break
                uid = point['card']['id']
                assert uid not in excluded and not state['received'] and not state['latch']
                engine.access.relocate(arena, state, hand, long, np.zeros(3))
                assert not guard.violations(arena.data, update=False)
                args = (np.zeros_like(hand.actor.gain), state['q'], state['prev'], state['ref'], hand.limits[0])
                cut = long.P.cache._Cut(state['state'], False, args)
                ref, key = np.asarray(public['ref'][:5]), np.asarray(request['choice']['f'])
                variants = movements(key, ref, limits, bank[0], banks)
                rates = np.stack([v[0] for v in variants])
                applied = np.pad(rates[:, :-DELAY], ((0, 0), (DELAY, 0), (0, 0)))
                first = int(np.flatnonzero(np.any(applied[0] != applied[1], axis=1))[0])
                row = dict(game=int(state['index'][0]), id=uid, leg=leg, first_applied=first,
                           fallback=[v[1] for v in variants], key=key.tolist(), ref=ref.tolist())
                for material, level in rig.LEVELS.items():
                    policies = [prior.Policy('clock', DELAY, None, limits, 60*key[2], ref, v) for v in rates]
                    with (engine.native.source.surface(arena, sim, engine.LEVELS['regular']),
                          rig.response(arena, sim, level)):
                        out, u, q, steps = forks.evaluate(long, sim, arena, cut, policies)
                        wins = [out['legal']]
                        with patch.object(advance, 'LEAD', forks.H-32):
                            for dz in wide.HEIGHTS[1:]:
                                shifted = native.A.shifted(arena, cut, dz)
                                alt, _ = advance.extended(arena, sim, shifted, False, applied)
                                wins.append(alt['legal'])
                    n = min(steps)
                    assert first < n and abs(q[:, 0]-public['q']).max() < 1.e-10
                    np.testing.assert_array_equal(q[0, :first+1], q[1, :first+1])
                    arms = {}
                    for i, name in enumerate(ARMS):
                        np.testing.assert_array_equal(u[i, :steps[i]], applied[i, :steps[i]])
                        rec = prior.observed(policies[i], out, u[i], q[i], i, steps[i], n)
                        rec['wins'] = [bool(w[i]) for w in wins]
                        exit_record = out['exit'][i]
                        rec['exit'] = (exit_record[2:5].tolist()
                                       if rec['contact'] and exit_record[1] == 1 else None)
                        arms[name] = rec
                    row[material] = dict(common=n, arms=arms)
                    if material == 'stock':
                        old = original.pop((uid, leg))
                        assert all(arms['original'][k] == old[k] for k in ('sent','wins','contact','steps'))
                        previous = q.copy()
                    else:
                        for i, name in enumerate(ARMS):
                            plain = row['stock']['arms'][name]
                            assert arms[name]['contact'] == plain['contact']
                            size = min(steps[i], plain['steps'])
                            if not plain['contact']:
                                np.testing.assert_array_equal(previous[i, :size], q[i, :size])
                rows.append(row)
                if len(rows) % 10 == 1:
                    print(len(rows), round(prior.cpu(), 2), flush=True)
    finally:
        arena.close()
        stock.close()
    doc = dict(rows=rows, missing=sorted(original), levels=rig.LEVELS, heights=wide.HEIGHTS,
               limits=limits.tolist(), delay=DELAY, pins=practice.pins(files),
               cpu=prior.cpu(), practice_cpu=log['cpu'])
    with OUTPUT.open('x') as f:
        json.dump(doc, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')
    print(len(rows), doc['cpu'], doc['practice_cpu'], flush=True)


if __name__ == '__main__':
    run()
