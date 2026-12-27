"""CL1777. Test the need for earlier associations before actual first differences."""
import json
from pathlib import Path

import numpy as np

from . import rally_reuse_score as score
from .rally_reuse_score import job, screen, policy, ROOT, read

LOCK = 'e882748390080503f74e7556f3e00d68de5ba58cb1be4f5fee21e3d0c41741ab'
OUT = ROOT/'credit.json'


def histories(prior, episodes, key):
    active = [pair for episode in episodes.values() for pair in episode]
    older = [pair for k, episode in episodes.items() if k != key for pair in episode]
    shifted = [(x, active[j-len(active)//2][1]) for j, (x, _) in enumerate(active)]
    return dict(update=prior+active, fixed=prior, previous=prior+older,
                reset=prior+episodes[key], shifted=prior+shifted)


def sample(prior, episodes, key, lesson, limit):
    data = histories(prior, episodes, key)
    x = np.array(lesson['packet'])/policy.SCALE
    target = np.array(lesson['target'])
    guesses = {name: policy.predict(hist, x) for name, hist in data.items()}
    np.testing.assert_array_equal(guesses['update'], lesson['expected'])
    truth = float(np.linalg.norm(target))
    need = {name: float(np.linalg.norm(z)) for name, z in guesses.items()}
    use = {name: n > limit for name, n in need.items()}
    assert use['update'] == lesson['early']
    errors = {name: float(np.linalg.norm(z-target)) for name, z in guesses.items()}
    return dict(need=need, use=use, truth=truth, errors=errors)


def remove(prior, episodes, key, lesson, limit):
    x = np.array(lesson['packet'])/policy.SCALE
    switches = []
    for dropped in episodes:
        if dropped == key:
            continue
        other = [pair for k, group in episodes.items() if k != dropped for pair in group]
        if bool(np.linalg.norm(policy.predict(prior+other, x)) > limit) != lesson['early']:
            switches.append(list(dropped))
    return dict(tried=len(episodes)-1, switches=switches)


def evaluate(games, records, prior, limit):
    episodes, rows, decisions, shared = {}, [], [], []
    for key, group in games.items():
        if 'fixed' not in group:
            continue
        record = records[key, 'update']
        active = group['update']
        uid = active['points'][0]['card']['id']
        episodes[key] = []
        paired = score.compare(active, group['fixed'])
        old = score.compare(active, group['original'])
        for j, (e, cue) in enumerate(zip(record['lessons'], active['requests'][1:], strict=True), 1):
            tick = cue['tick']-e['lead']
            result = sample(prior, episodes, key, e, limit)
            row = dict(panel=key[0], i=key[1], id=uid, leg=j, tick=tick, **result)
            rows.append(row)
            if tick == paired['first']:
                assert result['use']['fixed'] != result['use']['update']
                change = remove(prior, episodes, key, e, limit)
                decisions.append(dict(**row, compare=paired, omit=change))
            if tick == old['first'] and result['use']['fixed']:
                shared.append(dict(id=uid, leg=j, compare=old))
            episodes[key].append((np.array(e['packet'])/policy.SCALE, np.array(e['target'])))
    summary = {}
    for role in rows[0]['use']:
        summary[role] = dict(
            mean_mrad=float(np.mean([r['errors'][role] for r in rows]))*1000,
            high=sum(r['use'][role] for r in rows),
            disagree=sum(r['use'][role] != r['use']['update'] for r in rows),
            wrong=sum(r['use'][role] != (r['truth'] > limit) for r in rows))
    return dict(n=len(rows), stats=summary, first=decisions, shared=shared)


def main():
    plan = ROOT/'CREDIT.md'
    assert job.digest(plan) == LOCK
    data, files = score.complete.load()
    games, records = score.integrate(data)
    prior = policy.practice(read(screen.PRACTICE)['games'], screen.bank())
    limit = policy.Timing(prior, 'fixed').limit
    result = evaluate(games, records, prior, limit)
    main_score = json.loads(score.REPORT.read_bytes())['comparisons']['all']
    assert len(result['first']) == main_score['contrasts']['fixed']['changed']
    result.update(limit=limit, pins=screen.pins({plan, Path(__file__), *files, score.REPORT}))
    print('evidence', result['stats'])
    for r in result['first']:
        print(r['id'], r['leg'], r['compare']['delta'], r['use'], r['omit'])
    with OUT.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
