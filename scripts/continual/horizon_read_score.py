"""CL878. Verify the closed-loop consequence of selecting short or long predictions."""
from pathlib import Path
import sys
from time import process_time

from . import horizon_read as job, bound_labels_score as previous

old = previous.old
base = job.limited.job


def assess(data):
    turns = {k: v['reversals'] for k, v in data['position'].items()}
    rate = {k: v['position']['reversals_per_s'] for k, v in data['movement'].items()}
    difference = turns['applied']-turns['baseline']
    assert difference == 59
    direction = all(2*(turns[k]-turns['short']) >= difference and rate[k] > rate['short']
                    for k in ('applied', 'long'))
    tests = {}
    for k, other in [('short', 'long'), ('long', 'short')]:
        scores = data['summary']
        checks = old.quality.retention(scores[k], scores['baseline'], data['position'][k],
                                       data['position']['baseline'])
        checks['whole'] = rate[k] <= 1.1*rate['baseline']
        pairs = {j: old.wins(pair, scores[k], scores[j]) for j, pair in data['comparisons'][k].items()}
        assert set(pairs) == {'baseline', 'frozen', other}
        tests[k] = dict(checks=checks, comparisons=pairs,
                        passed=all(checks.values()) and all(v['passed'] for v in pairs.values()))
    return dict(tests=tests, direction=direction)


def report():
    from . import follow_games as live, evidence_games_score as audit
    from .second_encounter import worker, digest
    start = process_time()
    motor = job.limited.model.job.engine.motor
    limits = motor.Motor(False).limits[:, :5]
    files = {Path(m.__file__) for m in (job, job.limited, base, previous, old, old.opening, old.quality,
                                       old.opening.check, old.opening.check.motion, motor)}
    files.update((Path(__file__), motor.BANK, base.ORIGINAL))
    roster = live.panel.ALLOCATION
    games, cpu = audit.verify(job.ROOT, job.ROLES, live, files, 8, roster)
    for module, roles in [(job.limited, ('applied',)), (base, ('baseline', 'frozen'))]:
        path = module.ROOT/'results.json'
        files.add(path)
        record = worker._read(path)
        assert all(digest(p) == v for p, v in record['pins'].items())
        ref, _ = audit.verify(module.ROOT, module.ROLES, live, files, 8, roster)
        games.update({k: ref[k] for k in roles})
    cards = worker._read(roster)['deck']['assessment'][16:24]
    ids = worker._read(base.ORIGINAL)['ids']
    counts = {}
    for k, runs in games.items():
        audit.proof.count(runs, 'frozen' if k == 'frozen' else 'carry')
        assert [g['points'][0]['card'] for g in runs] == cards
        for g in runs:
            old.opening.check.recount(g, ids)
        tick = runs[0]['requests'][0]['tick']
        assert [tick, runs[0]['points'][0]['actions'][tick]] == record['first']['baseline']
        counts[k] = previous.account(runs, 'applied' if k in job.ROLES else k, limits)
    data = audit.assess(games, 'short')
    del data['contrasts']
    data['counts'] = counts
    data['comparisons'] = {k: {j: audit.compare(games[k], games[j]) for j in ('baseline','frozen',other)}
                           for k, other in [('short','long'), ('long','short')]}
    data['openings'] = {k: old.opening.openings(v) for k, v in games.items()}
    assert len({tuple((r['tick'], r['card']) for r in rows) for rows in data['openings'].values()}) == 1
    for field in ('position', 'reference'):
        data[field] = {k: old.quality.aggregate(v, field) for k, v in data['openings'].items()}
    data['movement'] = {k: old.opening.check.movement(v) for k, v in games.items()}
    data.update(assess(data))
    del data['comparisons']
    data['cpu'] = cpu + process_time()-start
    print(data['direction'], {k: row['passed'] for k, row in data['tests'].items()}, data['cpu'])
    worker._write(job.ROOT/'results.json', dict(
        **data, pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    report()
