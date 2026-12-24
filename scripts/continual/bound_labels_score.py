"""CL876. Recount the clipped axes and the resulting outcomes."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import bound_labels as job, plain_update_score as old


def account(runs, role, limits):
    stride, lo, hi = limits
    n = total = 0
    clips = np.zeros(5, dtype=int)
    excluded = np.zeros(5, dtype=int)
    changed = np.zeros(5, dtype=int)
    per_game = []
    for game in runs:
        before = clips.copy()
        ref = np.array([v[3] for p in game['points'] for v in p['obs']])
        actions = np.array([v[:5] for p in game['points'] for v in p['actions']])
        for r in game['requests']:
            t = r['tick']
            end = min(t+46, r.get('recovery', len(ref)))
            origin, following = ref[t:end-1], ref[t+1:end]
            proposed = actions[t:end-1]
            np.testing.assert_array_equal(following, np.clip(origin+stride*proposed, lo, hi))
            actual = (following-origin)/stride
            mask = np.abs(proposed-actual) > job.TOL
            assert np.all((following[mask] == np.broadcast_to(lo, mask.shape)[mask]) |
                          (following[mask] == np.broadcast_to(hi, mask.shape)[mask]))
            clips += mask.sum(axis=0)
            # Each label at this origin is used once per later read in the same movement.
            weight = np.arange(len(mask), 0, -1)
            total += int(weight.sum())*5
            n += proposed.size
            if role == 'omit':
                excluded += weight@mask
            if role == 'shift':
                excluded += weight@np.roll(mask, 2, axis=1)
            if role == 'applied':
                changed += weight@mask
        if role != 'frozen':
            assert game['history'] == total
        per_game.append((clips-before).tolist())
    return dict(clips=clips.tolist(), origins=n, per_game=per_game, possible=total,
                changed=changed.tolist(), omitted=excluded.tolist(),
                fitted=total-int(excluded.sum()) if role != 'frozen' else 0)


def assess(data):
    tests = {}
    base = 'baseline'
    for k in ('applied', 'omit'):
        scores = data['summary']
        checks = old.quality.retention(scores[k], scores[base], data['position'][k], data['position'][base])
        checks['whole'] = (data['movement'][k]['position']['reversals_per_s'] <=
                           1.10 * data['movement'][base]['position']['reversals_per_s'])
        pairs = {j: old.wins(pair, scores[k], scores[j]) for j, pair in data['comparisons'][k].items()}
        assert set(pairs) == {'baseline', 'frozen', 'shift'}
        tests[k] = dict(checks=checks, comparisons=pairs,
                        passed=all(checks.values()) and all(v['passed'] for v in pairs.values()))
    return tests


def report():
    from . import follow_games as live, evidence_games_score as audit
    from .second_encounter import worker, digest
    start = process_time()
    motor = job.model.job.engine.motor
    limits = motor.Motor(False).limits[:, :5]
    files = {Path(m.__file__) for m in (job, old, old.opening, old.quality, old.opening.check,
                                       old.opening.check.motion, job.model, job.job, motor)}
    source = job.job.ROOT/'results.json'
    files.update((Path(__file__), source, motor.BANK, job.job.ORIGINAL))
    record = worker._read(source)
    assert all(digest(p) == v for p, v in record['pins'].items())
    roster = live.panel.ALLOCATION
    ref, _ = audit.verify(job.job.ROOT, job.job.ROLES, live, files, 8, roster)
    games, cpu = audit.verify(job.ROOT, job.ROLES, live, files, 8, roster)
    games.update(baseline=ref['baseline'], frozen=ref['frozen'])
    cards = worker._read(roster)['deck']['assessment'][16:24]
    ids = worker._read(job.job.ORIGINAL)['ids']
    counts = {}
    for k, runs in games.items():
        audit.proof.count(runs, 'frozen' if k == 'frozen' else 'carry')
        assert [g['points'][0]['card'] for g in runs] == cards
        for g in runs:
            old.opening.check.recount(g, ids)
        tick = runs[0]['requests'][0]['tick']
        assert [tick, runs[0]['points'][0]['actions'][tick]] == record['first']['baseline']
        counts[k] = account(runs, k, limits)
    labels = record['diagnosis']['baseline']['identities'][0]
    assert counts['baseline']['origins'] == labels['n']
    assert sum(counts['baseline']['clips']) == labels['n']-labels['exact']
    data = audit.assess(games, 'applied')
    del data['contrasts']
    data['counts'] = counts
    data['comparisons'] = {k: {j: audit.compare(games[k], games[j]) for j in ('baseline','frozen','shift')}
                           for k in ('applied','omit')}
    data['openings'] = {k: old.opening.openings(v) for k, v in games.items()}
    assert len({tuple((r['tick'], r['card']) for r in rows) for rows in data['openings'].values()}) == 1
    for field in ('position', 'reference'):
        data[field] = {k: old.quality.aggregate(v, field) for k, v in data['openings'].items()}
    data['movement'] = {k: old.opening.check.movement(v) for k, v in games.items()}
    data['tests'] = assess(data)
    del data['comparisons']
    data['cpu'] = cpu + process_time()-start
    print({k: row['passed'] for k, row in data['tests'].items()}, data['cpu'])
    worker._write(job.ROOT/'results.json', dict(
        **data, pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    report()
