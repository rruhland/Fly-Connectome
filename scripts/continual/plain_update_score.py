"""CL875. Matched tests of fixed and horizon-dependent prior strength."""
from pathlib import Path
import sys
from time import process_time

from . import plain_update as job, precision_return_score as opening
from . import plain_update_replay as replay

quality = opening.previous.prior


def wins(comparison, candidate, other):
    delta = [row['delta'] for row in comparison['rows']]
    assert sum(delta) == comparison['delta'] == candidate['total']-other['total']
    assert sum(delta)-max(0, *delta) == comparison['without_best']
    passed = (sum(delta) >= 4 and comparison['without_best'] > 0 and sum(x > 0 for x in delta) >= 2
              and candidate['median'] >= other['median'] and candidate['zeros'] <= other['zeros'])
    return dict(**{k: v for k, v in comparison.items() if k not in ('passed', 'wins', 'losses')},
                wins=sum(x > 0 for x in delta), losses=sum(x < 0 for x in delta), passed=passed)


def assess(data):
    scores = data['summary']
    base = 'baseline'
    tests = {}
    for k in ('uniform', 'fixed'):
        checks = quality.retention(scores[k], scores[base], data['position'][k], data['position'][base])
        checks['whole'] = (data['movement'][k]['position']['reversals_per_s'] <=
                           1.10 * data['movement'][base]['position']['reversals_per_s'])
        contrasts = {other: wins(pair, scores[k], scores[other])
                     for other, pair in data['comparisons'][k].items()}
        assert set(contrasts) == {'baseline', 'frozen'} | ({'fixed'} if k == 'uniform' else set())
        benefit = all(checks.values()) and all(contrasts[j]['passed'] for j in (base, 'frozen'))
        tests[k] = dict(checks=checks, comparisons=contrasts, benefit=benefit)
    return dict(tests=tests, transfer=tests['uniform']['benefit']
                and tests['uniform']['comparisons']['fixed']['passed'])


def fractions(d):
    result = {}
    for k in ('n', 'absolute', 'changed'):
        total = sum(v[k] for v in d['decisions'].values())
        short = sum(v[k] for h, v in d['decisions'].items() if int(h) <= 2)
        result[k] = dict(total=total, short=short, fraction=short/total if total else None)
    return result


def report():
    from . import follow_games as live, evidence_games_score as audit
    from .second_encounter import worker, digest
    start = process_time()
    files = {Path(m.__file__) for m in (job, replay, opening, quality, opening.check, opening.check.motion)}
    files.update((Path(__file__), job.ORIGINAL, job.earlier.source.STATE))
    roster = live.panel.ALLOCATION
    cards = worker._read(roster)['deck']['assessment'][16:24]
    original = worker._read(job.ORIGINAL)
    assert all(digest(p) == v for p, v in original['pins'].items())
    games, cpu = audit.verify(job.ROOT, job.ROLES, live, files, job.N, roster)
    first, diagnosis = {}, {}
    for i, (role, runs) in enumerate(games.items()):
        audit.proof.count(runs, 'frozen' if role == 'frozen' else 'carry')
        assert [g['points'][0]['card'] for g in runs] == cards
        for g in runs:
            opening.check.recount(g, original['ids'])
        tick = runs[0]['requests'][0]['tick']
        first[role] = (tick, runs[0]['points'][0]['actions'][tick])
        detail = worker._read(job.ROOT/role/f'replay-{i}.json')['diagnosis']
        diagnosis[role] = dict(**detail, shares=fractions(detail))
        assert bool(detail['decisions']) == (role != 'frozen')
    assert all(item == first['baseline'] for item in first.values())
    data = audit.assess(games, 'uniform')
    data['comparisons'] = dict(uniform=data.pop('contrasts'),
                               fixed={k: audit.compare(games['fixed'], games[k]) for k in ('baseline', 'frozen')})
    data['first'], data['diagnosis'] = first, diagnosis
    data['openings'] = {k: opening.openings(v) for k, v in games.items()}
    assert len({tuple((r['tick'], r['card']) for r in rows) for rows in data['openings'].values()}) == 1
    for field in ('position', 'reference'):
        data[field] = {k: quality.aggregate(v, field) for k, v in data['openings'].items()}
    data['movement'] = {k: opening.check.movement(v) for k, v in games.items()}
    data.update(assess(data))
    del data['comparisons']
    for k in games:
        print(k, data['position'][k], data['movement'][k]['position']['reversals_per_s'], diagnosis[k])
    data['cpu'] = cpu + process_time()-start
    print('Transfer', data['transfer'], 'CPU', data['cpu'])
    worker._write(job.ROOT/'results.json', dict(
        **data, pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    report()
