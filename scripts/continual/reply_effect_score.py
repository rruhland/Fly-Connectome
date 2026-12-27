"""CL1829. Paired optical changes, native witnesses and full-game contrasts."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import reply_effect_native as native, reply_effect_games as active
from .reply_effect_native import HEIGHTS_MM, MODES, ROOT, KEYS, TRIALS, study, sample
from .reply_effect_games import smooth, cpu, read, pins, digest, replay, reference, audit

RESULT = ROOT/'results.json'
GRID = ROOT/'grid.json'


def split(rows):
    """Always compare both physical branches of each launch, resolution by resolution."""
    selected = sorted(set(r['i'] for r in rows))
    results = {}
    for body in ('own', 'other'):
        outcomes = {}
        for role in KEYS:
            series = [r for r in rows if r['role'] == role]
            assert selected == [r['i'] for r in series]
            wins, contacts = (np.array([r[body][field] for r in series], int)
                              for field in ('wins', 'contacts'))
            assert wins.shape == contacts.shape == (len(selected), len(HEIGHTS_MM), len(MODES))
            assert (wins <= contacts).all()
            outcomes[role] = dict(wins=wins, contacts=contacts)
        summary = {}
        for j, mode in enumerate(MODES):
            f, r = (outcomes[k]['wins'][:, :, j] for k in KEYS)
            c = [outcomes[k]['contacts'][:, :, j] for k in KEYS]
            per_pair = (r-f).sum(1)
            summary[mode] = dict(won=[int(x[:, 0].sum()) for x in (f, r)],
                                 contact=[int(x[:, 0].sum()) for x in c],
                                 all_heights=[int(x.min(1).sum()) for x in (f, r)],
                                 awards=[int(x.sum()) for x in (f, r)],
                                 gained=int((r[:, 0] > f[:, 0]).sum()), lost=int((r[:, 0] < f[:, 0]).sum()),
                                 net=int(per_pair.sum()), omit=int(per_pair.sum()-max(0, *per_pair)),
                                 per_start={str(i): [int(f[l].sum()), int(r[l].sum())]
                                            for l, i in enumerate(selected)})
        results[body] = summary
    results['arm'] = {m: sum(int(np.sum(np.asarray(r['own']['wins'])[:, j] !=
                                       np.asarray(r['other']['wins'])[:, j])) for r in rows)
                      for j, m in enumerate(MODES)}
    return results


def grid():
    data = read(TRIALS)
    assert data['modes'] == list(MODES) and data['heights'] == HEIGHTS_MM
    assert all(digest(k) == h for k, h in data['pins'].items())
    rows = data['rows']
    assert len(rows) == 18
    files = {Path(__file__), TRIALS, *map(Path, data['pins'])}
    pairs = list(sample.pairs(files))
    for k, (r, case) in enumerate(zip(rows, pairs, strict=True)):
        i, j, role, cause, tick, p, req = case
        assert (i, j, role, cause) == (r['i'], r['j'], r['role'], r['cause'])
        np.testing.assert_array_equal(native.predictions(req, pairs[k^1][-1]), r['forecasts'])
        assert r['own']['wins'][0][0] == p['placements']['delivered'][j]['near_landed']
        a = np.asarray(r['moves'])
        assert abs(a).max() <= .8 and a.shape == (len(MODES), native.H, 5)
        b = rows[k^1]
        np.testing.assert_array_equal(a[-1, r['lead']:r['lead']+46],
                                      np.asarray(b['moves'])[1, b['lead']:b['lead']+46])
    results = {c: split([r for r in rows if r['cause'] == c]) for c in ('scalar', 'revision')}
    checks = {}
    for mode in ('remove', 'exchange'):
        row = results['revision']['own'][mode]
        deltas = {int(i): b-a for i, (a, b) in row['per_start'].items()}
        checks[mode] = all(deltas[i] > 0 for i in (13, 15)) and sum(
            d for i, d in deltas.items() if i not in (13, 15)) >= 0
    output = dict(results=results, checks=checks, robust=all(checks.values()),
                  early=sum(r['early'] for r in rows), intervals=sum(r['verified'] for r in rows),
                  pins=pins(files), native_cpu=data['cpu'], cpu=cpu())
    with GRID.open('x') as f:
        json.dump(output, f, allow_nan=False)
        f.write('\n')
    print('robust', checks, 'cpu', cpu())


def games():
    from scripts.experimental import tt462_streak_witness as oracle
    from . import intercept_games as motor, rally_advance_score as score, rally_advance_placement as placement

    data = read(smooth.GAME)
    locked, prior = active.inputs()
    assert locked == data['pins']
    deck, old, base = reference.roster()
    files = {smooth.GAME, Path(__file__), Path(oracle.__file__), Path(score.__file__),
             Path(placement.__file__), *map(Path, locked)}
    roles = ('smooth', 'raw', 'fixed', 'original')
    groups = {k: [] for k in roles}
    events = []
    changes = []
    with motor.context():
        a = study.player('raw', old)
        for i, row in enumerate(data['rows']):
            assert i == row['i'] and row['before'] == study.snapshot(a)
            group = active.baselines(i, base, prior)
            source = row['source']
            if source not in group:
                file = ROOT/f'{source}.json.gz'
                files.add(file)
                assert digest(file) == data['branches'][source]
                game = read(file)
            else:
                game = group[source]
            g = dict(game, requests=row['requests'], history=row['after']['lessons'])
            for j, point in enumerate(g['points']):
                assert oracle.required_serve(deck, i, j) == (point['card'], point['shot'])
            group['smooth'] = g
            audit.judge(g)
            a.begin((-1, 1)[i % 2])

            def logged(start, replacement, k):
                old_tape = previous(start, replacement, k)
                new = smooth.resume(start, replacement, k)
                assert np.array_equal(start[:k], new[:k])
                events.append(dict(i=i, k=k,
                    peak=[float(np.max(abs(np.diff(tape[k-1:k+7], axis=0)))) for tape in (old_tape, new)],
                    debt=[float(np.linalg.norm(np.sum((replacement-tape)[:k+6], axis=0)))
                          for tape in (old_tape, new)]))
                return new

            previous = study.policy.resume
            with patch.object(study.policy, 'resume', logged):
                assert replay.reissue(a, g, data['ready']) is None
            assert a.requests == g['requests'] and row['after'] == study.snapshot(a)
            for key in roles:
                groups[key].append(group[key])
    scores = {role: score.aggregate(items) for role, items in groups.items()}
    scores['smooth']['gain_history'] = score.optical.audit(groups['smooth'], 'carry', None, 0)
    contrasts = {k: score.contrasted(groups['smooth'], groups[k]) for k in roles[1:]}
    for i, (a, b, choice) in enumerate(zip(groups['smooth'], groups['raw'],
                                             contrasts['raw']['rows'], strict=True)):
        assert choice['first'] == data['rows'][i]['first']
        info = placement.trace(a, b, choice)
        if info:
            changes.append(dict(i=i, **info))
    s = scores['smooth']
    gates = dict(complete=len(data['rows']) == 24, median=s['median'] >= scores['raw']['median'],
                 opening=s['zeros'] <= scores['raw']['zeros'], net=contrasts['fixed']['trimmed'] > 0)
    for k in ('raw', 'fixed'):
        for m in ('rapid_rate', 'absolute'):
            gates[k+'_'+m] = s['motion']['measured'][m] <= scores[k]['motion']['measured'][m]
    out = dict(scores=scores, effects=contrasts, changes=changes, revisions=events,
               gates=gates, advance=all(gates.values()), n=len(data['rows']), new=len(data['branches']),
               stop=data['stop'], game_cpu=data['cpu'], pins=pins(files), cpu=cpu())
    with RESULT.open('x') as f:
        json.dump(out, f, allow_nan=False, default=lambda v: v.tolist())
        f.write('\n')
    print('totals', [(r, t['total'], t['median']) for r, t in scores.items()])
    print('gates', gates, 'cpu', cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    {'games': games, 'grid': grid}[sys.argv[1]]()
