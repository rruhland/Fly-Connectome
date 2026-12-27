"""CL1859. Reconstruct public decisions before summarizing the paired native grades."""
from collections import Counter
from pathlib import Path
import json

import numpy as np

from . import stroke_update_native as run
from . import after_bounce_score as scoring
from . import rally_reuse_score as audit
from .stroke_update_native import policy, digest, pins, cpu, read, TRIALS, RESULT

ROLES = policy.ROLES


def verify(data, files):
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import intercept_memory_trials as train

    assert all(digest(k) == h for k, h in data['pins'].items())
    assert data['heights'] == run.trial.HEIGHTS
    files.update((Path(__file__), Path(scoring.__file__), Path(audit.__file__), TRIALS,
                  *map(Path, data['pins'])))
    cases, games, shift = run.inputs(files)
    limits, arm = np.asarray(data['limits']), body.Arm()
    bank = train.training(files)[0]
    prior, eligible = run.practice(games, bank, limits, arm, shift)
    assert data['practice'] == [prior.n, eligible]
    rows = data['rows']
    decisions = run.moves(cases[:len(rows)], prior, bank, limits, arm, shift)
    for r, (proposal, tapes, case) in zip(rows, decisions, strict=True):
        assert proposal == {k: r[k] for k in proposal}
        np.testing.assert_array_equal(tapes, r['tapes'])
        assert r['wins'][0][0] == case[-1]['near_landed']
        assert r['hits'][0][0] == (case[-1]['near_contact'] is not None)
        assert r['steps'] == [len(q) for q in r['q']]
        assert len(r['wins']) == (9 if len(set(r['wins'][0])) > 1 else 3)
        assert not np.any(np.asarray(r['wins']) & ~np.asarray(r['hits']))
        for k in ROLES:
            a = tapes[r['index']['grid_'+k]]
            refs = run.archive.targets(np.asarray(r['origin']), a, limits)[1:]/run.encoder.PERIOD
            np.testing.assert_allclose(refs, np.rint(refs), atol=1.e-9, rtol=0.)
    return len(cases)


def early(rows, n):
    seen = Counter()
    selected = []
    for r in rows:
        if seen[r['key']] < n:
            selected.append(r)
        seen[r['key']] += 1
    return selected


def forecast(rows):
    selected = [r for r in rows if r['label'] is not None]
    result = {}
    for name, group in (('first', early(selected, 1)), ('five', early(selected, 5)), ('all', selected)):
        result[name] = dict(n=len(group))
        if group:
            for k in ROLES[1:]:
                diff = [np.subtract(r['details']['estimates'][k], r['label']) for r in group]
                result[name][k] = float(1000.*np.mean(np.linalg.norm(diff, axis=1)))
    return result


def contrast(rows, candidate, other):
    scores, changes = Counter(), []
    effects = []
    active = []
    for r in rows:
        a, b = (r['index'][k] for k in (candidate, other))
        wins = np.asarray(r['wins'], dtype=int)
        delta = int(wins[0, a]-wins[0, b])
        scores[r['key']] += delta
        if delta:
            changes.append(dict(key=r['key'], j=r['j'], delta=delta,
                                counts=wins[:, [b, a]].sum(0).tolist(),
                                contacts=[r['hits'][0][i] for i in (b, a)]))
        if a != b:
            active.append(r)
            n = min(r['steps'][a], r['steps'][b], r['measured'], 47)
            q = np.subtract(r['q'][a][:n], r['q'][b][:n])
            u = np.subtract(r['tapes'][a][:n-1], r['tapes'][b][:n-1])
            where = np.flatnonzero(np.any(u, axis=1))
            effects.append([int(where[0]) if len(where) else n, float(abs(q).max()/run.encoder.PERIOD)])
    net = sum(scores.values())
    return dict(changes=changes, gains=sum(r['delta'] > 0 for r in changes),
                losses=sum(r['delta'] < 0 for r in changes), net=net, omit=net-max(0, *scores.values()),
                different=len(active), first_write=sum(v[0] == 0 for v in effects),
                at_least_one_count=sum(v[1] >= 1 for v in effects),
                median_counts=float(np.median(effects, axis=0)[1]) if effects else None)


def summary(rows, prefix):
    scores = {}
    active = [r for r in rows if r['index'][prefix+'base'] != r['index'][prefix+'carry']]
    for k in ROLES:
        role = prefix+k
        win = scoring.awards(rows, 'wins', role)
        hits = scoring.awards(rows, 'hits', role)
        stats = dict(legal=int(win[:, 0].sum()), contacts=int(hits[:, 0].sum()),
                     heights=win.sum(0).tolist(), stable=int(win.min(1).sum()),
                     first=int(scoring.awards(early(rows, 1), 'wins', role)[:, 0].sum()),
                     first5=int(scoring.awards(early(rows, 5), 'wins', role)[:, 0].sum()),
                     against_base=contrast(rows, role, prefix+'base'))
        if k != 'carry':
            stats['carry_vs'] = contrast(rows, prefix+'carry', role)
        if k in ('base', 'carry') and active:
            stats['motion'] = scoring.movement(active, role)
        scores[k] = stats
    return scores


def gates(scores):
    c, b = scores['carry'], scores['base']
    vs = c['against_base']
    checks = dict(save=vs['gains'] >= 2, protect=vs['losses'] == 0, omit=vs['omit'] > 0,
                  stable=c['stable'] >= b['stable'])
    for k in ('jerk', 'rapid_rate'):
        checks[k] = not vs['different'] or c['motion']['measured'][k] <= b['motion']['measured'][k]
    checks['learn'] = all(scores[k]['carry_vs']['net'] > 0 for k in ROLES if k not in ('base', 'carry'))
    return checks


def report(rows):
    return dict(n=len(rows), games=len({r['key'] for r in rows}),
                forecasts=sum(bool(r['details']) for r in rows),
                accuracy_mm=forecast(rows), continuous=summary(rows, ''), grid=summary(rows, 'grid_'))


def main():
    files = set()
    data = read(TRIALS)
    total = verify(data, files)
    rows = data['rows']
    full = report(rows)
    panels = {k: report([r for r in rows if r['panel'] == k]) for k in sorted({r['panel'] for r in rows})}
    criteria = {k: gates(full[k]) for k in ('continuous', 'grid')}
    out = dict(full=full, panels=panels, complete=len(rows) == total, criteria=criteria,
               reissues=sum(len(r['wins'])*len(r['tapes']) for r in rows),
               practice=data['practice'], pins=pins(files), active_cpu=data['cpu'], cpu=cpu())
    with RESULT.open('x') as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write('\n')
    print(criteria, full['accuracy_mm'], cpu())


if __name__ == '__main__':
    main()
