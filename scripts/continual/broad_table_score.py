"""CL1769. Reconstruct decisions from the measured prefixes and score native reissues."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import broad_table_native as job
from .broad_table_native import ROOT, ROLES, policy

REPORT = ROOT/'results.json'


def motion(vectors):
    turns = ((vectors[:-1]*vectors[1:] < 0) & (np.minimum(abs(vectors[:-1]), abs(vectors[1:])) > .001))
    rapid = [sum(np.diff(np.flatnonzero(x)) <= 3) for x in turns.T]
    return dict(turns=turns.sum(axis=0), rapid=rapid,
                variation=np.abs(np.diff(vectors, axis=0)).sum(axis=0),
                power=(vectors**2).sum(axis=0),
                jerk=((3600*np.diff(vectors, n=2, axis=0))**2).sum(axis=0),
                n=len(vectors))


def aggregate(rows):
    n = sum(r['n'] for r in rows)
    data = {k: np.sum([r[k] for r in rows], axis=0) for k in rows[0] if k != 'n'}
    jerk = data.pop('jerk')/(n-2*len(rows))
    power = data.pop('power')/n
    return dict(n=n, rms=float(np.sqrt(power.mean())),
                ratio=float(np.sqrt(jerk.sum()/power.sum())),
                rms_axes=np.sqrt(power).tolist(),
                ratio_axes=np.sqrt(jerk/np.maximum(power, 1.e-20)).tolist(),
                **{k: values.tolist() for k, values in data.items()})


def read(path):
    with gzip.open(path) as f:
        return json.load(f)


def observation(data, row):
    base = row['outcomes'][row['ids'][ROLES.index('frozen')]]
    n = min(row['lead'], policy.MAX_READS)
    return np.asarray(base['q'][:n+1]), np.asarray(base['u'][:n])*np.asarray(data['limits'])[0, :5]


def reconstruct(data, previous, inverse):
    assert list(ROLES) == data['roles']
    assert np.array_equal(inverse, data['weights'])
    observers = [policy.Observer(inverse, k) for k in policy.ROLES]
    sequence = []
    windows = defaultdict(int)
    for i, r in enumerate(data['rows']):
        old = previous[i]
        assert all(r[k] == old[k] for k in ('panel', 'id', 'game', 'leg', 'lead'))
        assert r['stock_steps'] == old['steps'][2]
        assert r['leg'] == (1 if not i or previous[i-1]['id'] != r['id'] else previous[i-1]['leg']+1)
        phase, delay = job.schedule(r['panel'], r['game'])
        assert r['phase'] == phase and np.array_equal(delay, r['delay'])
        if r['leg'] == 1:
            for reader in observers:
                reader.begin()
        q, increments = observation(data, r)
        picked = [m.choose(q, increments).tolist() for m in observers]+[r['delay']]
        np.testing.assert_array_equal(observers[0].prob, r['belief'])
        assert len(set(map(tuple, picked))) == len(r['outcomes'])
        first = r['outcomes'][0]
        count = min(len(v['q']) for v in r['outcomes'])
        assert count > r['lead']
        for a in r['outcomes']:
            assert a['q'][:r['lead']+1] == first['q'][:r['lead']+1]
            assert a['u'][:r['lead']] == first['u'][:r['lead']]
            u = np.asarray(a['u'])
            sent = job.deliver(u, delay)
            assert a['delivered'] == job.digest_array(sent)
            assert u.shape == (72, 5) and np.max(abs(u)) <= .8
            assert not a['legal'] or a['hit']
            assert (all(isinstance(v, bool) for v in a['shifts']) if a['legal']
                    else a['shifts'] == [None, None])
            a['stable'] = a['legal'] and all(a['shifts'])
            a['motion'] = dict(issued=motion(u[:count-1]), applied=motion(sent[:count-1]),
                               measured=motion(np.diff(a['q'][:count], axis=0)))
            a['motion']['measured']['variation'] *= 60
            for k in ('jerk', 'power'):
                a['motion']['measured'][k] *= 60**2
        a = {role: r['outcomes'][idx] for role, idx in zip(ROLES, r['ids'], strict=True)}
        assert [v['ages'] for v in a.values()] == picked
        if phase != 'changed':
            assert a['frozen']['stable'] == all(w[2] for w in old['wins'])
        windows[r['panel'], phase] += 1
        sequence.append(dict(panel=r['panel'], phase=phase, id=r['id'], leg=r['leg'], delay=delay,
                             lead=r['lead'], actions=a, age=windows[r['panel'], phase],
                             tracks=old['revision']['length']))
    return sequence


def paired(rows, name, ref, metric):
    gains, losses = [], []
    by_launch = defaultdict(int)
    for r in rows:
        a, b = r['actions'][name], r['actions'][ref]
        delta = int(a[metric])-int(b[metric])
        by_launch[r['id']] += delta
        if delta:
            (gains if delta > 0 else losses).append([r['id'], r['leg']])
    return dict(gained=len(gains), lost=len(losses), wins=gains, defeats=losses,
                trimmed=sum(by_launch.values())-max(0, *by_launch.values()))


def summarize(rows):
    records = {}
    for name in ROLES:
        moves = [r['actions'][name] for r in rows]
        exact = np.array([r['delay'] == a['ages'] for r, a in zip(rows, moves, strict=True)])
        mismatch = sum(a['u'] != r['actions']['frozen']['u'] for r, a in zip(rows, moves, strict=True))
        encounters = sum(a['u'] != r['actions']['carry']['u'] for r, a in zip(rows, moves, strict=True))
        records[name] = dict(**{k: sum(a[k] for a in moves) for k in ('hit', 'legal', 'stable')},
                             exact=exact.sum(axis=0).tolist(), all_exact=int(exact.all(axis=1).sum()),
                             changed=mismatch, differs=encounters,
                             motor={k: aggregate([a['motion'][k] for a in moves])
                                    for k in ('issued', 'applied', 'measured')},
                             carry_vs={k: paired(rows, 'carry', name, k) for k in ('legal', 'stable')})
    return dict(n=len(rows), launches=len(set(r['id'] for r in rows)), roles=records)


def groups(sequence):
    yield 'all', sequence
    for panel in (914, 1102):
        for phase in ('first', 'changed', 'restored'):
            yield f'{panel}_{phase}', [r for r in sequence if r['panel'] == panel and r['phase'] == phase]
    for phase in ('changed', 'restored'):
        rows = [r for r in sequence if r['phase'] == phase]
        yield phase, rows
        yield phase+'_first', [r for r in rows if r['age'] == 1]
        yield phase+'_early', [r for r in rows if r['age'] <= 5]
        yield phase+'_later', [r for r in rows if r['age'] > 5]
        yield phase+'_opening', [r for r in rows if r['leg'] == 1]
        yield phase+'_short', [r for r in rows if r['tracks'] <= 4]
        yield phase+'_long', [r for r in rows if r['tracks'] > 4]


def verdict(groups):
    if groups['all']['n'] != 228:
        return dict(complete=False, advance=False)
    blocks = [groups[f'{p}_changed']['roles'] for p in (914, 1102)]
    whole = groups['all']['roles']
    restore = groups['restored']['roles']
    broad = all(block['carry'][k] > block[other][k] for block in blocks
                for other in ('frozen', 'pooled') for k in ('legal', 'stable'))
    memory = all(whole[r]['carry_vs']['legal']['trimmed'] > 0 for r in ('prefix', 'reset', 'one', 'two'))
    protected = (not restore['frozen']['carry_vs']['legal']['lost'] and
                 sum(restore['carry']['motor']['measured']['rapid']) <=
                 sum(restore['frozen']['motor']['measured']['rapid']))
    return dict(complete=True, broad=broad, memory=memory, protected=protected,
                advance=broad and memory and protected)


def main():
    data = read(job.TRIALS)
    assert all(job.digest(p) == h for p, h in data['pins'].items())
    old = read(job.SOURCE)['rows']
    games = read(job.PRACTICE)['games']
    inverse, n = policy.fit(job.practice(games))
    assert n == data['samples']
    sequence = reconstruct(data, old, inverse)
    scores = {k: summarize(rows) for k, rows in groups(sequence) if rows}
    result = verdict(scores)
    times = [r['ms'] for r in data['rows']]
    summary = dict(groups=scores, result=result, roles=ROLES,
                   ms=np.percentile(times, [50, 99, 100]).tolist(),
                   pins={str(p.resolve().relative_to(Path.cwd())): job.digest(p)
                         for p in (job.TRIALS, Path(__file__))}, cpu=process_time())
    with REPORT.open('x') as stream:
        json.dump(summary, stream, separators=(',', ':'), allow_nan=False)
        stream.write('\n')
    print(result, summary['ms'], process_time())
    for key, group in scores.items():
        print(key, group['n'], [v['legal'] for v in group['roles'].values()])


if __name__ == '__main__':
    main()
