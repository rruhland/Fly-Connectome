"""CL1777. Which earlier packet associations matter on a given public prefix?"""
from pathlib import Path
import json
import numpy as np

from . import rally_reuse_credit as credit
from .rally_reuse_credit import score, policy, screen, ROOT, read, job

PLAN = ROOT/'RETENTION.md'
LOCK = 'ae904439f7d3d4264ec7d8cc4ca0697a1a5b8ac8648bed0045be193f2d3e1003'
OUT = ROOT/'retention.json'


def prepared(lessons):
    return [(np.array(e['packet'])/policy.SCALE, np.array(e['target'])) for e in lessons]


def alternatives(histories, local):
    active = histories['update']+local
    x = {k: group+local for k, group in histories.items()}
    x.update(previous=histories['update'], reset=local)
    for n in range(1, 32):
        step = n*len(active)//32
        x[f'rotation{n}'] = [(packet, active[i-step][1]) for i, (packet, _) in enumerate(active)]
    return x


def original(index, point, requests):
    result = []
    for j, request in enumerate(requests[1:], 1):
        case = index[j]
        packet = point['obs'][request['tick']-case['lead']][1]
        assert request['choice']['f'] == case['f'] and packet == case['x']
        result.append((np.array(packet)/policy.SCALE, np.array(case['target'])))
    return result


def check(data):
    summary = json.loads(credit.OUT.read_bytes())
    limit = summary['limit']
    carried = {(r['panel'], r['i']): r['leg'] for r in summary['first']}
    practice = policy.practice(read(screen.PRACTICE)['games'], screen.bank())
    archive = read(screen.TEST)['rows']
    isolated = json.loads(screen.SCREEN.read_bytes())
    cases = {}
    for case, row in zip(archive, isolated['rows'], strict=True):
        assert all(case[k] == row[k] for k in ('panel', 'id', 'leg'))
        cases.setdefault((case['panel'], case['id']), {})[case['leg']] = {
            k: case[k] for k in ('f', 'x', 'lead')} | dict(target=row['target'])
    del archive

    originals = {panel: read(path)['games'] for panel, path in job.HISTORY.items()}
    records = {(r['panel'], r['i'], r['role']): r for r in data['rows']}
    histories = dict(update=[], frozen_games=[], original_games=[])
    results = {k: dict(error=[], wrong=0, changed=[], complete=0, kept=[], at=[])
               for k in alternatives(histories, [])}
    checked = 0
    for panel, games in originals.items():
        for i, game in enumerate(games):
            point, = game['points']
            uid = point['card']['id']
            local, diverged = [], set()
            update = records[panel, i, 'update']['lessons']
            for leg, e in enumerate(update, 1):
                packet, label = prepared([e])[0]
                seen = alternatives(histories, local)
                for name, records_so_far in seen.items():
                    r = results[name]
                    est = policy.predict(practice+records_so_far, packet)
                    high = bool(np.linalg.norm(est) > limit)
                    if name == 'update':
                        np.testing.assert_array_equal(est, e['expected'])
                    r['error'].append(float(np.linalg.norm(est-label)))
                    r['wrong'] += int(high != (np.linalg.norm(label) > limit))
                    if high != e['early']:
                        r['changed'].append([uid, leg])
                        diverged.add(name)
                    elif leg == carried.get((panel, i)):
                        r['at'].append(uid)
                        if name not in diverged:
                            r['kept'].append(uid)
                local.append((packet, label))
                checked += 1
            for name in results:
                results[name]['complete'] += int(name not in diverged)
            histories['update'].extend(local)
            histories['frozen_games'].extend(prepared(records[panel, i, 'fixed']['lessons']))
            histories['original_games'].extend(original(cases[panel, uid], point, game['requests']))
    assert checked == summary['n']
    for name, r in results.items():
        r['mean_mrad'] = float(1000*np.mean(r.pop('error')))
        if name in ('previous', 'update', 'rotation16', 'reset'):
            test = summary['stats']['shifted' if name == 'rotation16' else name]
            assert r['mean_mrad'] == test['mean_mrad'] and r['wrong'] == test['wrong']
            assert len(r['changed']) == test['disagree']
    first = []
    for row in summary['first']:
        uid = row['id']
        first.append(dict(id=uid, panel=row['panel'], leg=row['leg'], delta=row['compare']['delta'],
                     at=sum(uid in results[f'rotation{j}']['at'] for j in range(1, 32)),
                     kept=sum(uid in results[f'rotation{j}']['kept'] for j in range(1, 32))))
    return dict(n=checked, first=first, results=results)


def main():
    assert job.digest(PLAN) == LOCK
    data, files = score.complete.load()
    assert all(job.digest(k) == v for k, v in data['pins'].items())
    result = check(data)
    result['pins'] = screen.pins({PLAN, Path(__file__), *files, screen.SCREEN, credit.OUT})
    with OUT.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(result['first'])
    for name, r in result['results'].items():
        if name.startswith('rotation') and name != 'rotation16':
            continue
        print(name, r['mean_mrad'], len(r['changed']), r['wrong'], r['complete'], r['kept'])
    print(job.cpu())


if __name__ == '__main__':
    main()
