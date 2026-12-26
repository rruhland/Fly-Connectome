"""CL1481. Width of the terminal rate transition at fixed displacement and deadline."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import intercept_memory as decoder, queued_motion_trials as prior
from .queued_motion import references

ROOT = Path('artifacts/cl1481_approach_width')
SOURCE = prior.ROOT/'results.json'
WIDTHS = ('four', 'six')
HEIGHTS = (0., -.001, .001)


def widened(code, clock, ref, limits):
    """Integrate six ticks of linear rate change about the original midpoint."""
    base = decoder.decode(code, clock, ref, limits)
    t = max(7., clock+code[10])
    step, lo, hi = limits[:, :5]
    v = code[5:10]
    u = (code[:5]-4.*v)/(t-4.5)
    k = np.arange(len(base)+1)
    blend = decoder.ramp(k-t+7., 6.)
    path = (ref[:5]+(decoder.ramp(k, 1.)-blend)[:, None]*u
            +(blend-decoder.ramp(k-t-1., 4.))[:, None]*v)
    wide = np.clip(np.diff(np.clip(path, lo, hi), axis=0)/step, -.8, .8)
    # Equal analytic tails can differ at the last bit after subtraction.
    after = int(np.ceil(t-1.))
    wide[after:] = base[after:]
    if after >= len(base) or not np.array_equal(wide[:4], base[:4]):
        return base, base, 'clock'
    a, b = (references(ref[:5], rates, limits) for rates in (base, wide))
    if abs(a[after:]-b[after:]).max() > 1.e-10:
        return base, base, 'reference'
    return base, wide, None


def summarize(rows):
    report = prior.report(rows, WIDTHS)
    for name, other in (WIDTHS, WIDTHS[::-1]):
        report[name]['all_heights'] = sum(all(r['arms'][name]['wins']) for r in rows)
        saves = [r for r in rows if all(r['arms'][name]['wins'])
                 and not any(r['arms'][other]['wins'])]
        report[name]['repeatable'] = [[r['game'], r['id'], r['leg']] for r in saves]
        report[name]['halves'] = [len({r['id'] for r in saves if r['game']//12 == half})
                                  for half in (0, 1)]
    return report


def decision(stats, complete):
    if not complete:
        return 'incomplete'
    four, six = (stats['2'][k] for k in WIDTHS)
    smooth = six['measured']['jerk_speed'] <= four['measured']['jerk_speed']
    if smooth and all(four['halves']+six['halves']):
        return 'test_learning'
    if (smooth and six['against']['four']['trimmed'] > 0
            and six['all_heights'] >= four['all_heights'] and six['first'] >= four['first']
            and stats['3']['six']['legal'] >= stats['3']['four']['legal']):
        return 'test_fixed'
    return 'stop'


def sources():
    assert prior.digest(SOURCE) == '633e5eb5bd1b6ad6b63ec94368989cc6d46e91b2a7fc8978fb47b3439447a991'
    assert prior.digest(ROOT/'PROTOCOL.md') == '2db3fb29739e3e963020ee7034c0ccc6849224f267044dbff26957e2464bd0f8'
    old = json.loads(SOURCE.read_text())
    assert all(prior.digest(p) == h for p, h in old['pins'].items())
    files = {Path(p) for p in old['pins']} | {SOURCE, ROOT/'PROTOCOL.md', Path(__file__)}
    index = {(r['id'], r['leg'], int(d)):r['arms']['clock']
             for d, group in old['rows'].items() for r in group}
    assert len(index) == 117
    return files, index


def main():
    sys.setrecursionlimit(6000)
    core = max(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    files, original = sources()
    from . import intercept_memory_trials as study, feedback_forks as forks
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as native
    engine = study.engine
    advance = engine.native.advance
    bank, excluded, _ = study.training(files)
    cases = [c for slot in range(4) for c in study.cuts.cases(slot, files)]
    cases.sort(key=lambda c: (int(c[0]['index'][0]), c[3]))
    assert len(cases) == 93 and forks.H == 46
    rows = {'2': [], '3': []}
    arena, hand, sim, stock, guard = engine.access.setup(native, core, np.zeros(3))
    try:
        limits = hand.limits[:, :5]
        with native.L.P.S.C.NEAR.local.partner.enabled([]), native.L.P.T.course(arena):
            for state, point, _, leg, request, public in cases:
                if prior.cpu() >= 90:
                    break
                uid, game = point['card']['id'], int(state['index'][0])
                assert uid not in excluded and not state['received'] and not state['latch']
                engine.access.relocate(arena, state, hand, long, np.zeros(3))
                assert not guard.violations(arena.data, update=False)
                args = (np.zeros_like(hand.actor.gain), state['q'], state['prev'], state['ref'], hand.limits[0])
                cut = long.P.cache._Cut(state['state'], False, args)
                ref = np.asarray(public['ref'][:5])
                f = np.array(request['choice']['f'])
                idx, w = decoder.address(bank[0], f)
                code, clock = w@bank[1][idx], 60*f[2]
                policies, meta, applied = [], [], []
                for d in ((2, 3) if leg == 0 else (2,)):
                    a, b, fallback = widened(code, clock-d, ref, limits)
                    meta.append((d, fallback))
                    for rates in (a, b):
                        policies.append(prior.Policy('clock', d, None, limits, clock, ref, rates))
                        applied.append(np.pad(rates[:-d], ((d, 0), (0, 0))))
                with engine.native.source.surface(arena, sim, engine.LEVELS['regular']):
                    result, u, q, steps = forks.evaluate(long, sim, arena, cut, policies)
                    # Shifted contacts can terminate earlier or later. Supply the full
                    # commands even where the nominal callback stopped on a fault.
                    wins = [result['legal']]
                    with patch.object(advance, 'LEAD', forks.H-32):
                        for height in HEIGHTS[1:]:
                            changed = native.A.shifted(arena, cut, height)
                            alt, _ = advance.extended(arena, sim, changed, False, np.stack(applied))
                            wins.append(alt['legal'])
                assert abs(q[:, 0]-public['q']).max() < 1.e-10
                for j, (d, fallback) in enumerate(meta):
                    k = 2*j
                    n = min(steps[k:k+2])
                    arms = {}
                    for i, name in enumerate(WIDTHS, k):
                        np.testing.assert_array_equal(u[i, :steps[i]], applied[i][:steps[i]])
                        arms[name] = prior.observed(policies[i], result, u[i], q[i], i, steps[i], n)
                        arms[name]['wins'] = [bool(x[i]) for x in wins]
                    old = original.pop((uid, leg, d))
                    assert all(arms['four'][key] == old[key] for key in ('legal','contact','sent','steps'))
                    x, y = (references(ref, np.array(p.issued)[:n-1], limits) for p in policies[k:k+2])
                    rows[str(d)].append(dict(game=game, id=uid, leg=leg, common=n, arms=arms,
                        fallback=fallback, max_reference=float(abs(x-y).max()),
                        max_encoder=float(abs(q[k, :n]-q[k+1, :n]).max())))
                if len(rows['2']) % 10 == 1:
                    print(len(rows['2']), round(prior.cpu(), 2), flush=True)
    finally:
        arena.close()
        stock.close()
    stats = {d:summarize(group) for d, group in rows.items() if group}
    pins = {str(p.resolve().relative_to(Path.cwd())):prior.digest(p) for p in sorted(files)}
    doc = dict(rows=rows, summary=stats, missing=sorted(original), heights=HEIGHTS,
               decision=decision(stats, not original), pins=pins, cpu=prior.cpu())
    with (ROOT/'results.json').open('x') as out:
        json.dump(doc, out, allow_nan=False, separators=(',', ':'))
        out.write('\n')
    print(doc['decision'], doc['cpu'], stats, flush=True)


if __name__ == '__main__':
    main()
