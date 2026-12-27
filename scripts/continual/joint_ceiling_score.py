"""CL1789. Verify chronology and score matched motions without simulator setup."""
from collections import Counter
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import joint_ceiling_native as run
from .joint_ceiling_native import model, native, ROLES, ROOT

RESULTS = ROOT/'results.json'


def read(path):
    with gzip.open(path) as f:
        return json.load(f)


def motion(step):
    """Intervals are in radians, sampled at 60 Hz on a shared timeline."""
    a, b = step[:-1], step[1:]
    turns = (a*b < 0) & (np.minimum(abs(a), abs(b)) > .001)
    v = step*60.
    return dict(n=len(step), speed2=(v*v).sum(axis=0),
                jerk2=((3600*np.diff(v, n=2, axis=0))**2).sum(axis=0),
                turns=turns.sum(axis=0),
                rapid=np.array([np.sum(np.diff(np.flatnonzero(x)) <= 3) for x in turns.T]),
                variation=np.abs(np.diff(v, axis=0)).sum(axis=0))


def aggregate(traces):
    n = sum(t['n'] for t in traces)
    data = {k: np.sum([t[k] for t in traces], axis=0) for k in traces[0] if k != 'n'}
    speed2 = data.pop('speed2')/n
    jerk2 = data.pop('jerk2')/(n-2*len(traces))
    return dict(intervals=n, speed=float(np.sqrt(speed2.mean())), jerk=float(np.sqrt(jerk2.mean())),
                normalized=float(np.sqrt(jerk2.sum()/speed2.sum())),
                speed_axes=np.sqrt(speed2).tolist(), jerk_axes=np.sqrt(jerk2).tolist(),
                normalized_axes=np.sqrt(jerk2/np.maximum(1.e-20, speed2)).tolist(),
                **{k: v.tolist() for k, v in data.items()})


def hold_window(issued):
    """First common 100 ms after all commands have ended. No extension."""
    nonzero = np.any(np.abs(issued) > 1.e-10, axis=(0, 2))
    last = np.flatnonzero(nonzero)
    if len(last) and last[-1]+7 <= len(nonzero):
        return slice(last[-1]+1, last[-1]+7)
    return None


def action(record, index, name, issued, sent, n, step, window):
    a = record['outcomes'][index]
    assert not a['legal'] or a['hit']
    assert (all(isinstance(v, bool) for v in a['shifts']) if a['legal']
            else a['shifts'] == [None, None])
    u, applied = issued[:n]*step, sent[:n]*step
    q = np.asarray(a['q'][:n+1])
    delta = np.diff(q, axis=0)
    hold = None
    if window is not None:
        sample = delta[window]
        assert len(sample) == 6 and np.max(abs(u[window])) < 1.e-10
        path = np.vstack((np.zeros(5), np.cumsum(sample, axis=0)))
        hold = dict(travel=np.abs(sample).sum(axis=0),
                    overshoot=np.ptp(path, axis=0)-abs(path[-1]))
    return dict(legal=a['legal'], stable=a['legal'] and all(a['shifts']), hit=a['hit'],
                issued=motion(u), applied=motion(applied), measured=motion(delta), hold=hold,
                capacity=np.array(record['selected'][ROLES.index(name)]), hash=native.digest_array(issued),
                delivered=native.digest_array(sent))


def replay(data, old):
    assert data['roles'] == list(ROLES)
    limits = np.asarray(data['limits'])
    memories = [model.Memory(role) for role in model.ROLES]
    windows = Counter()
    rows = []
    for i, r in enumerate(data['rows']):
        prior = old[i]
        assert all(r[k] == prior[k] for k in ('panel', 'game', 'id', 'leg', 'lead'))
        assert r['leg'] == (1 if not i or old[i-1]['id'] != prior['id'] else old[i-1]['leg']+1)
        phase, cap = run.schedule(r['panel'], r['game'])
        assert phase == r['phase'] and np.array_equal(cap, r['cap'])
        assert r['revised'] == (prior['revision']['length'] <= 4 and prior['revision']['changed'])
        later = (np.array(r['final']), r['next_clock']) if r['revised'] else None
        before = np.array(prior['rates'][2][:r['lead']])
        intent = (before, np.array(r['initial']), r['clock'], later)
        chosen, issued, delivered, ids, _ = run.plan(intent, memories, r['leg'] == 1, cap)
        np.testing.assert_array_equal(chosen, r['selected'])
        assert list(map(native.digest_array, issued)) == r['commands']
        assert list(map(native.digest_array, delivered)) == r['delivered']
        assert ids == r['ids'] and len(delivered) == len(r['outcomes'])
        stock = r['outcomes'][ids[-1]]
        length = prior['steps'][2]
        assert stock['q'] == prior['q'][2][:length]
        assert stock['legal'] == prior['wins'][0][2] and stock['hit'] == prior['hit'][2]
        if stock['legal']:
            assert stock['shifts'] == [w[2] for w in prior['wins'][1:]]
        np.testing.assert_array_equal(issued[-1][:length], prior['rates'][2][:length])
        assert all(np.max(abs(u)) <= .8 for u in issued)
        valid, _ = run.update(memories, ids, r['outcomes'], issued, np.array(prior['ref']), limits)
        assert valid == r['valid']
        n = min(len(outcome['q']) for outcome in r['outcomes'])-1
        assert n > r['lead']
        window = hold_window(np.array(issued)[:, :n])
        actions = {name: action(r, idx, name, u, delivered[idx], n, limits[0, :5], window)
                   for name, idx, u in zip(ROLES, ids, issued, strict=True)}
        for name, a in actions.items():
            a['valid'] = valid.get(name)
        windows[r['panel'], phase] += 1
        rows.append(dict(id=r['id'], panel=r['panel'], phase=phase, cap=cap, leg=r['leg'],
                         age=windows[r['panel'], phase], actions=actions))
    return rows


def pair(rows, role, base, key):
    gain, loss, launches = [], [], Counter()
    for row in rows:
        a = row['actions']
        diff = int(a[role][key])-int(a[base][key])
        launches[row['id']] += diff
        if diff:
            (gain if diff > 0 else loss).append([row['id'], row['leg']])
    return dict(gain=gain, loss=loss, net=len(gain)-len(loss),
                trimmed=sum(launches.values())-max(0, *launches.values()))


def holds(actions):
    data = [a['hold'] for a in actions if a['hold'] is not None]
    if not data:
        return dict(n=0)
    out = dict(n=len(data))
    for key in ('travel', 'overshoot'):
        counts = np.asarray([a[key] for a in data])
        out[key] = dict(mean=counts.mean(axis=0).tolist(), maximum=counts.max(axis=0).tolist(),
                        sum_mean=float(counts.sum(axis=1).mean()), sum_max=float(counts.sum(axis=1).max()))
    return out


def summarize(rows):
    results = {}
    for role in ROLES:
        acts = [r['actions'][role] for r in rows]
        s = {k: sum(a[k] for a in acts) for k in ('legal', 'stable', 'hit')}
        s['vs_ordinary'] = pair(rows, role, 'ordinary', 'legal')
        s['carry_vs'] = {k: pair(rows, 'carry', role, k) for k in ('legal', 'stable')}
        for key in ('hash', 'delivered'):
            s[key+'_changes'] = sum(r['actions'][role][key] != r['actions']['ordinary'][key] for r in rows)
        differences = np.abs(np.asarray([r['cap']-a['capacity'] for r, a in zip(rows, acts, strict=True)]))
        s['within_015'] = (differences <= .01500001).sum(axis=0).tolist()
        s['valid'] = np.sum([a['valid'] for a in acts], axis=0).tolist() if role in model.LEARNERS else None
        s['within_all'] = int((differences <= .01500001).all(axis=1).sum())
        s['motion'] = {k: aggregate([a[k] for a in acts]) for k in ('issued', 'applied', 'measured')}
        s['holds'] = holds(acts)
        results[role] = s
    return dict(n=len(rows), launches=len(set(r['id'] for r in rows)), roles=results)


def groups(rows):
    yield 'all', rows
    for phase in ('first', 'changed', 'restored'):
        block = [r for r in rows if r['phase'] == phase]
        yield phase, block
        for panel in (914, 1102):
            yield f'{panel}_{phase}', [r for r in block if r['panel'] == panel]
        yield phase+'_start', [r for r in block if r['age'] == 1]
        yield phase+'_early', [r for r in block if r['age'] <= 5]
        yield phase+'_later', [r for r in block if r['age'] > 5]
        yield phase+'_opening', [r for r in block if r['leg'] == 1]


def decision(scores):
    if scores['all']['n'] != 228:
        return dict(complete=False, advance=False)
    totals = scores['all']['roles']
    c, o = (totals[r]['motion']['measured'] for r in ('carry', 'ordinary'))
    checks = dict(complete=True,
                  changed=all(scores[f'{p}_changed']['roles']['ordinary']['carry_vs'][k]['net'] > 0
                              for p in (914, 1102) for k in ('legal', 'stable')),
                  memory=all(totals[r]['carry_vs']['legal']['trimmed'] > 0
                             for r in ('ordinary', 'fixed', 'rotate', 'reset')),
                  restored=not scores['restored']['roles']['ordinary']['carry_vs']['legal']['loss'],
                  turns=sum(c['rapid']) <= sum(o['rapid']), jerk=c['normalized'] <= o['normalized'],
                  speed=c['speed'] >= .95*o['speed'])
    return dict(checks, advance=all(checks.values()))


def main():
    data = read(run.TRIALS)
    assert all(native.digest(p) == v for p, v in data['pins'].items())
    rows = replay(data, read(native.SOURCE)['rows'])
    scores = {k: summarize(v) for k, v in groups(rows) if v}
    result = decision(scores)
    nominal = sum(len(r['outcomes']) for r in data['rows'])
    shifts = sum(2*int(a['legal']) for r in data['rows'] for a in r['outcomes'])
    summary = dict(groups=scores, result=result, roles=ROLES, nominal=nominal, shifted=shifts,
                   us=np.percentile([r['us'] for r in data['rows']], [50, 99, 100], axis=0).tolist(),
                   pins={str(p.resolve().relative_to(Path.cwd())): native.digest(p)
                         for p in (run.TRIALS, Path(__file__))}, cpu=process_time())
    with RESULTS.open('x') as f:
        json.dump(summary, f, separators=(',', ':'), allow_nan=False)
        f.write('\n')
    print(result, nominal, shifts, process_time())
    for key, d in scores.items():
        print(key, d['n'], [(r['legal'], r['stable']) for r in d['roles'].values()])


if __name__ == '__main__':
    main()
