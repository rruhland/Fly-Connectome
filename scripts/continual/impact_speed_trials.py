"""CL1498. Native paired comparison including exact reissue of both CL1493 banks."""
from pathlib import Path
import json
import os
import sys
from unittest.mock import patch

import numpy as np

from . import impact_speed_practice as practice, interactive_credit_trials as baseline
from .impact_speed_practice import ROOT, old, prior
from .interactive_credit_trials import DELAY, wide

ARMS = ('alternative', 'expanded')
OUTPUT = ROOT/'branches.json'


def movement(delta):
    return dict(prior.movement(delta), speed=float(60*np.sqrt(np.mean(np.sum(delta**2, axis=1)))))


def verify(policy, out, sent, q, i, steps, n, wins):
    stats = prior.observed(policy, out, sent[i], q[i], i, steps[i], n)
    stats['wins'] = [bool(w[i]) for w in wins]
    event = out['exit'][i]
    stats['exit'] = event[2:5].tolist() if stats['contact'] and event[1] == 1 else None
    return stats


def run():
    sys.setrecursionlimit(6000)
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    from . import intercept_memory_trials as study, feedback_forks as forks, racket_drive as rig
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as native

    files = {Path(__file__), practice.LOG, practice.COORDS, baseline.OUTPUT, practice.PLAN}
    files.update(Path(m.__file__) for m in (baseline, practice, wide, forks, rig, prior))
    assert prior.digest(baseline.OUTPUT) == '66c929e6bc11cf99942c46027cefb29c953c813893681961a958ff2e37b948f6'
    data, log = [json.loads(p.read_text()) for p in (baseline.OUTPUT, practice.LOG)]
    assert all(prior.digest(p) == h for d in (data,log) for p,h in d['pins'].items())
    assert data['levels'] == rig.LEVELS and tuple(data['heights']) == wide.HEIGHTS
    assert data['delay'] == DELAY == 2 and not data['missing'] and not OUTPUT.exists()
    engine = study.engine
    advance = engine.native.advance
    bank, excluded, _ = study.training(files)
    with np.load(old.COORDS) as a, np.load(practice.COORDS) as b:
        banks = (bank[1], a['coordinates'], b['coordinates'])
    assert all(c.shape == (2216, 11) for c in banks)
    cases = [r for slot in range(4) for r in study.cuts.cases(slot, files)]
    cases.sort(key=lambda r: (int(r[0]['index'][0]), r[3]))
    assert len(cases) == len(data['rows']) == 93 and forks.H == 46
    rows = []
    arena, hand, sim, stock, guard = engine.access.setup(native, core, np.zeros(3))
    try:
        limits = hand.limits[:, :5]
        np.testing.assert_array_equal(limits, data['limits'])
        with np.load(practice.INTERFACE) as interface:
            np.testing.assert_array_equal(limits, interface['limits'][:, :5])
        with native.L.P.S.C.NEAR.local.partner.enabled([]), native.L.P.T.course(arena):
            for example, saved in zip(cases, data['rows'], strict=True):
                if prior.cpu()+log['cpu'] >= 179:
                    break
                state, point, _, leg, request, public = example
                game, uid = int(state['index'][0]), point['card']['id']
                assert (game, uid, leg) == (saved['game'], saved['id'], saved['leg'])
                assert uid not in excluded and not state['received'] and not state['latch']
                ref, key = np.asarray(public['ref'][:5]), np.asarray(request['choice']['f'])
                np.testing.assert_array_equal(ref, saved['ref'])
                np.testing.assert_array_equal(key, saved['key'])
                engine.access.relocate(arena, state, hand, long, np.zeros(3))
                assert not guard.violations(arena.data, update=False)
                args = (np.zeros_like(hand.actor.gain), state['q'], state['prev'], state['ref'], hand.limits[0])
                cut = long.P.cache._Cut(state['state'], False, args)
                variants = baseline.movements(key, ref, limits, bank[0], banks)
                assert saved['fallback'] == [v[1] for v in variants[:2]]
                rates = np.stack([v[0] for v in variants])
                assert abs(rates).max() <= .8
                applied = np.pad(rates[:, :-DELAY], ((0, 0), (DELAY, 0), (0, 0)))
                diff = np.flatnonzero(np.any(applied[1] != applied[2], axis=1))
                first = int(diff[0]) if diff.size else None
                indices, weights = wide.decoder.address(bank[0], key)
                terminal = [(weights@codes[indices])[5:10].tolist() for codes in banks[1:]]
                row = dict(game=game, id=uid, leg=leg, first_applied=first, terminal=terminal,
                           fallback=[v[1] for v in variants[1:]])
                for material, level in rig.LEVELS.items():
                    policies = [prior.Policy('clock', DELAY, None, limits, 60*key[2], ref, x) for x in rates]
                    with (engine.native.source.surface(arena, sim, engine.LEVELS['regular']),
                          rig.response(arena, sim, level)):
                        out, u, q, steps = forks.evaluate(long, sim, arena, cut, policies)
                        wins = [out['legal']]
                        with patch.object(advance, 'LEAD', forks.H-32):
                            for dz in wide.HEIGHTS[1:]:
                                shifted = native.A.shifted(arena, cut, dz)
                                alt, _ = advance.extended(arena, sim, shifted, False, applied)
                                wins.append(alt['legal'])
                    assert abs(q[:, 0]-public['q']).max() < 1.e-10
                    for i, size in enumerate(steps):
                        np.testing.assert_array_equal(u[i, :size], applied[i, :size])
                    old_n = min(steps[:2])
                    assert old_n == saved[material]['common']
                    for i, label in enumerate(baseline.ARMS):
                        check = verify(policies[i], out, u, q, i, steps, old_n, wins)
                        assert check == saved[material]['arms'][label], (uid, leg, material, label)
                    n = min(steps[1:])
                    k = min(n, first+1) if first is not None else n
                    np.testing.assert_array_equal(q[1, :k], q[2, :k])
                    arms = {}
                    for i, label in enumerate(ARMS, 1):
                        stats = verify(policies[i], out, u, q, i, steps, n, wins)
                        stats['issued'] = movement(rates[i, :n-1]*limits[0])
                        stats['measured'] = movement(np.diff(q[i, :n], axis=0))
                        arms[label] = stats
                    row[material] = dict(common=n, arms=arms)
                rows.append(row)
                if len(rows) % 10 == 1:
                    print(len(rows), round(prior.cpu(), 2), flush=True)
    finally:
        arena.close()
        stock.close()
    missing = [[r['id'], r['leg']] for r in data['rows'][len(rows):]]
    result = dict(rows=rows, missing=missing, caps=log['speed'], terminal=(.8*limits[0]).tolist(),
                  pins=old.pins(files), cpu=prior.cpu(), practice_cpu=log['cpu'])
    with OUTPUT.open('x') as f:
        json.dump(result, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')
    print(len(rows), result['cpu'], result['practice_cpu'], flush=True)


if __name__ == '__main__':
    run()
