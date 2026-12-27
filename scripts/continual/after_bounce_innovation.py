"""CL1837. Did the movement need more time or a new optical estimate?"""
import json
from pathlib import Path
import os
import sys

import numpy as np

from . import after_bounce_score as scoring
from .after_bounce_score import native, archive, policy, ROOT, OUT, read, cpu, pins, digest

PLAN = ROOT / 'INNOVATION.md'
TRIALS = ROOT / 'wait.json.gz'
RESULTS = ROOT / 'wait.json'
ROLES = ('base', 'fresh', 'stalled', 'early', 'hindsight')


def renewal(track):
    """Continue from the first rise pair, stopping at a departure from simple extrapolation."""
    stream = iter(track)
    seen = []

    def prefix():
        for x in stream:
            seen.append(x)
            yield x
    sample = policy.sight(prefix())
    if sample is None:
        return None
    k, old, _ = sample
    prev = seen[-1]
    for j in range(k+1, k+5):
        x = next(stream, None)
        if x is None or x[4] >= -.85 or x[1] <= -1.34:
            return None
        v = np.asarray(prev[3:])
        expected = v*(1.-.13*np.linalg.norm(v)/60.)-np.array([0., 0., 9.81/60.])
        error = np.linalg.norm(x[3:]-expected)
        if error > .001:
            try:
                f, _ = policy.arrival_clock.flight(x, True)
            except ValueError:
                return None
            f[2] += j/60.
            return j, k, f, old, float(error)
        prev = x
    return None


def proposals(games, cases, limits, arm, shift, previous):
    weights = policy.tracking.practice(games).weights()
    for item, record in zip(cases, previous, strict=True):
        s, p, at, req, outcome = item
        base = s['proposal']
        row = {k: record[k] for k in ('i', 'j', 'at', 'verified', 'label', 'learned_at')}
        assert (s['i'], s['j'], at) == (row['i'], row['j'], row['at'])
        np.testing.assert_array_equal(base, record['tapes'][0])
        sample = renewal(x[1] for x in p['obs'][at:at+row['verified']])
        row.update(k=None, details={}, index=dict.fromkeys(ROLES, 0))
        tapes = [base]
        if sample is not None:
            k, old, fresh, stale, change = sample
            assert old == record['k'] and k < row['learned_at']
            np.testing.assert_array_equal(stale, record['details']['raw']['f'])
            row.update(k=k, delay=k-old, change=change)
            forecasts = dict(fresh=fresh, stalled=stale, early=np.array(record['early']))
            # This deliberately unavailable diagnostic is evaluated last.
            forecasts['hindsight'] = np.array(row['label'])
            refs = policy.tracking.references(np.array(p['obs'][at][3][:5]), base, limits)
            measured = policy.tracking.prediction(refs, weights)
            for role, f in forecasts.items():
                tape, detail = policy.feedback(arm, shift, base, limits, refs, measured, f, k)
                row['details'][role] = detail
                assert np.array_equal(tape[:k], base[:k]) and np.max(abs(tape)) <= .8
                if detail['changed']:
                    row['index'][role] = len(tapes)
                    tapes.append(tape)
        yield row, np.stack(tapes), item


def run():
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import braking_credit as job, late_meeting_drive as replay
    assert not TRIALS.exists()
    prior = read(OUT)
    assert all(digest(path) == h for path, h in prior['pins'].items())
    files = {PLAN, OUT, Path(__file__), Path(native.__file__), *map(Path, prior['pins'])}
    games, cases = native.inputs(files)
    limits = np.asarray(prior['limits'])
    arm, shift = body.Arm(), job.engine.load_shift()
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for row, tapes, case in proposals(games, cases, limits, arm, shift, prior['rows']):
                state, prev = case[0], prior['rows'][len(rows)]
                if len(tapes) == 1:
                    # No active changes. Require exact equality through the whole proposal.
                    assert np.array_equal(tapes[0], prev['tapes'][0])
                    for key in ('q', 'steps', 'approach', 'exit'):
                        row[key] = prev[key][:1]
                    row['measured'] = prev['measured']
                    row['tapes'] = tapes.tolist()
                    for key in ('hits', 'wins'):
                        row[key] = [x[:1] for x in prev[key][:3]]
                else:
                    args = (np.zeros_like(hand.actor.gain), state['q'], state['prev'], state['ref'], hand.limits[0])
                    cut = long.P.cache._Cut(state['state'], False, args)
                    native.evaluate(t, job, replay, (long, sim, arena), cut, tapes, row, case)
                    np.testing.assert_array_equal(row['q'][0], prev['q'][0])
                    assert all(a[0] == b[0] for a, b in zip(row['wins'], prev['wins']))
                rows.append(row)
                if len(rows) % 30 == 0:
                    print(len(rows), round(cpu(), 2), flush=True)
                if cpu() >= 180.:
                    break
    finally:
        arena.close()
        stock.close()
    native.study.save(TRIALS, dict(rows=rows, roles=ROLES, pins=pins(files), cpu=cpu()))


def score():
    from scripts.experimental import tt1065_rotary_transfer as body
    data = read(TRIALS)
    assert all(digest(p) == h for p, h in data['pins'].items())
    files = {TRIALS, Path(__file__), Path(scoring.__file__), *map(Path, data['pins'])}
    rows = data['rows']
    prior = read(OUT)
    games, cases = native.inputs(files)
    with np.load(scoring.SHIFT) as z:
        shift = z['shift']
    test = proposals(games, cases, np.array(prior['limits']), body.Arm(), shift, prior['rows'])
    for r in rows:
        sample, tapes, _ = next(test)
        assert sample == {k: r[k] for k in sample}
        np.testing.assert_array_equal(tapes, r['tapes'])
        assert len(r['wins']) == (3 if len(set(r['wins'][0])) == 1 else 9)
        assert not np.any(np.array(r['wins']) & ~np.array(r['hits']))
    eligible = [r for r in rows if r['k'] is not None]
    changed = [r for r in rows if len(r['tapes']) > 1]
    stats = {}
    for role in ROLES:
        win = scoring.awards(rows, 'wins', role)
        hit = scoring.awards(rows, 'hits', role)
        st = stats[role] = dict(legal=int(win[:, 0].sum()), contacts=int(hit[:, 0].sum()),
            stable=int(win.min(1).sum()), heights=win.sum(0).tolist(), control=scoring.contrast(rows, role),
            changes=sum(r['index'][role] > 0 for r in rows), motion=scoring.movement(changed, role))
        if role != 'base':
            error = np.abs([np.subtract(r['details'][role]['f'], r['label']) for r in eligible])
            st.update(mae=error.mean(0).tolist(), below=int(sum(r['details'][role]['f'][1] < .78
                                                               for r in eligible)))
    f = stats['fresh']
    gates = dict(coverage=len(rows) == 180, protect=not f['control']['losses'],
                 gain=f['control']['gains'] >= 2, omit=f['control']['omit'] > 0)
    for k in ('early', 'stalled'):
        gates[k+'_error'] = f['mae'][1] < stats[k]['mae'][1]
        gates[k+'_awards'] = f['legal'] > stats[k]['legal']
    for k in ('rapid_rate', 'jerk'):
        gates[k] = f['motion']['measured'][k] <= stats['base']['motion']['measured'][k]
    out = dict(stats=stats, gates=gates, advance=all(gates.values()), n=len(rows), eligible=len(eligible),
               active=len(changed), delays=np.bincount([r['delay'] for r in eligible]).tolist(),
               reissued=sum(len(r['tapes'])*len(r['wins']) for r in changed), cpu=cpu(),
               pins=pins(files), active_cpu=data['cpu'])
    with RESULTS.open('x') as fp:
        json.dump(out, fp, indent=2, allow_nan=False)
        fp.write('\n')
    print(gates, cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    {'run': run, 'score': score}[sys.argv[1]]()
