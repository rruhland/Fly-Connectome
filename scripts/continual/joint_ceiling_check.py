"""CL1789. Independent association replay and ordinary-delivery comparisons."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import joint_ceiling_challenge as trial
from .joint_ceiling_challenge import LEARNERS, ROLES, ROOT, score, native, model

OUT = ROOT/'checks.json'


def mark(angles):
    """Independent scan of completed encoder intervals in integer counts."""
    increments = np.diff(np.rint(np.array(angles)/model.COUNT).astype(int), axis=0)
    result = []
    for v in increments.T:
        turns = [i for i in range(1, len(v)) if v[i-1]*v[i] < 0]
        result.append(any(b-a <= 3 for a, b in zip(turns, turns[1:])))
    return np.array(result)


def reconstruct(r, memory):
    cue = r['panel'] == 510
    first = r['leg'] == int(not cue)
    if first:
        memory['erase'].fill(False)
    before = np.array(r['before']).reshape(-1, 5)
    initial = np.array(r['initial'])
    later = (np.array(r['final']), r['next_clock']) if r['final'] is not None else None
    intent = before, initial, r['clock'], later
    batch, ids = trial.rates(intent, memory, first, 46 if cue else 72)
    assert ids == r['ids']
    assert list(map(native.digest_array, batch)) == r['commands']
    assert len(r['commands']) == len(set(r['commands'])) == len(r['outcomes'])
    moves = dict(zip(ROLES, batch[ids], strict=True))
    for name in LEARNERS:
        mask = np.roll(memory[name], 2) if name == 'wrong' else memory[name]
        np.testing.assert_array_equal(moves[name], np.where(mask, moves['fixed'], moves['ordinary']))
    assert np.array_equal(moves['ordinary'][:r['lead']], before)
    return moves


def measure(q, u, n, step, window):
    sampled = np.asarray(q[:n+1])
    result = dict(issued=score.motion(u[:n]*step), measured=score.motion(np.diff(sampled, axis=0)),
                  hold=None)
    if window is not None:
        start, end = window.start, window.stop
        assert end <= n and np.max(abs(u[start:])) < 1.e-10
        path = sampled[start:end+1]
        result['hold'] = dict(travel=abs(np.diff(path, axis=0)).sum(axis=0),
                              overshoot=np.ptp(path, axis=0)-abs(path[-1]-path[0]))
    return result


def check(data, memory):
    assert data['roles'] == list(ROLES)
    step = np.array(data['limits'])[0, :5]
    rows, changes = [], []
    for r in data['rows']:
        cue = r['panel'] == 510
        moves = reconstruct(r, memory)
        n = min(len(a['q']) for a in r['outcomes'])-1
        window = score.hold_window(np.stack(list(moves.values())))
        if window and window.stop > n:
            window = None
        actions = {}
        for name, idx in zip(ROLES, r['ids'], strict=True):
            a = r['outcomes'][idx]
            assert not a['legal'] or a['hit']
            u = moves[name]
            delta = np.flatnonzero(np.any(u[:n] != moves['ordinary'][:n], axis=1))
            if len(delta):
                k = int(delta[0])
                assert a['q'][:k+1] == r['outcomes'][0]['q'][:k+1]
            actions[name] = dict(legal=a['legal'], stable=a['legal'] and all(a['shifts']), hit=a['hit'],
                                 changed=bool(len(delta)),
                                 **measure(a['q'], u, n, step, window))
            if name in LEARNERS and not (name == 'freeze' and cue):
                flags = mark(a['q'])
                if np.any(flags & ~memory[name]):
                    changes.append([r['id'], r['leg'], name, np.flatnonzero(flags & ~memory[name]).tolist()])
                memory[name] |= flags
        rows.append(dict(id=r['id'], leg=r['leg'], panel=r['panel'], actions=actions))
    assert data['memory'] == {k: v.tolist() for k, v in memory.items()}
    return rows, changes


def summary(rows):
    roles = {}
    for name in ROLES:
        actions = [r['actions'][name] for r in rows]
        result = {k: sum(a[k] for a in actions) for k in ('hit', 'legal', 'stable', 'changed')}
        result['motion'] = {k: score.aggregate([a[k] for a in actions]) for k in ('issued', 'measured')}
        result['hold'] = score.holds(actions)
        result['against'] = {k: score.pair(rows, name, 'ordinary', k) for k in ('legal', 'stable')}
        result['active_vs'] = score.pair(rows, 'active', name, 'legal')
        roles[name] = result
    return dict(n=len(rows), launches=len({r['id'] for r in rows}), roles=roles)


def smooth(scores, name):
    base, candidate = (scores['roles'][k] for k in ('ordinary', name))
    m, b = (v['motion']['measured'] for v in (candidate, base))
    return dict(preserved=not candidate['against']['legal']['loss'], stable=candidate['stable'] >= base['stable'],
                turns=sum(m['rapid']) <= .8*sum(b['rapid']),
                jerk=m['normalized'] <= .95*b['normalized'], speed=m['speed'] >= .95*b['speed'],
                hold=(not candidate['hold']['n'] or
                      candidate['hold']['travel']['sum_max'] <= base['hold']['travel']['sum_max']))


def result(scores):
    complete = scores['early']['n'] == 228 and scores['cue']['n'] == 93
    rules = {k: {p: smooth(scores[p], k) for p in ('early', 'cue')} for k in ROLES[1:]}
    passed = [k for k, blocks in rules.items() if complete and all(all(v.values()) for v in blocks.values())]
    learning = ('active' in passed and all(scores['all']['roles'][r]['active_vs']['trimmed'] > 0
                                           for r in ('erase', 'fixed', 'wrong'))
                and scores['cue']['roles']['freeze']['active_vs']['net'] > 0)
    return dict(complete=complete, checks=rules, passed=passed, learning=learning)


def main():
    scores, changes, total, contacts = {}, {}, [], {}
    memory = trial.history()
    for part, path in trial.PARTS.items():
        data = score.read(path)
        assert all(native.digest(k) == v for k, v in data['pins'].items())
        rows, changes[part] = check(data, memory)
        total += rows
        contacts[part] = dict(nominal=sum(len(r['outcomes']) for r in data['rows']),
                              shifted=2*sum(int(a['legal']) for r in data['rows'] for a in r['outcomes']))
        scores[part] = summary(rows)
        first_leg = int(part != 'cue')
        scores[part+'_opening'] = summary([r for r in rows if r['leg'] == first_leg])
        for panel in sorted({r['panel'] for r in rows}):
            group = [r for r in rows if r['panel'] == panel]
            scores[str(panel)] = summary(group)
            scores[f'{panel}_first5'] = summary(group[:5])
            scores[f'{panel}_later'] = summary(group[5:])
    scores['all'] = summary(total)
    pins = {str(p.resolve().relative_to(Path.cwd())): native.digest(p)
            for p in (Path(__file__), *trial.PARTS.values())}
    obj = dict(pins=pins, groups=scores, contacts=contacts, changes=changes, result=result(scores),
               cpu=process_time())
    with OUT.open('x') as f:
        json.dump(obj, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')
    print(obj['result'], obj['contacts'], obj['cpu'])
    for key in ('early', 'cue'):
        print(key)
        for name, r in scores[key]['roles'].items():
            m = r['motion']['measured']
            print(name, r['legal'], r['stable'], r['changed'], sum(m['rapid']), m['normalized'])


if __name__ == '__main__':
    main()
