"""CL1769. Disentangle cross-joint practice and online updates on matched movements."""
from pathlib import Path
import json
from time import process_time

import numpy as np

from . import broad_table_score as score, broad_table_challenge as challenge
from .broad_table_challenge import ROLES, ROOT, policy, job

REPORT = ROOT/'checks.json'


def diagnostic(x, y, full, mono):
    held = x.copy()
    held[:, 4::5] = 0
    change = np.mean(abs(((x-held)@full)[:, 0]))
    return dict(reads=len(x), pan_roll=float(np.corrcoef(x[:, 0], x[:, 4])[0, 1]),
                pan_change_mrad=1000*float(change),
                mae_mrad={k: (1000*abs(y-z).mean(axis=0)).tolist()
                          for k, z in [('raw', x[:, :5]), ('inverse', x@full), ('mono', x@mono)]})


def inspect(rows, original, full, mono):
    limits = np.array(original['limits'])
    readers = challenge.observers(full, mono)
    all_x, all_y = [], []
    for i, r in enumerate(rows):
        prev = original['rows'][i]
        assert all(prev[k] == r[k] for k in ('game', 'panel', 'id', 'leg', 'lead'))
        phase, delay = challenge.schedule(r['group'], r['panel'], r['game'])
        assert phase == r['phase'] and delay.tolist() == r['delay']
        selected = {k: r['outcomes'][j] for k, j in zip(ROLES, r['ids'], strict=True)}
        ref = selected['frozen']
        n = min(policy.MAX_READS, r['lead'])
        issued = np.array(ref['u'][:r['lead']])
        recovered = challenge.assigned(readers, r['leg'], ref, r['lead'], issued, limits)
        assert recovered+[r['delay']] == [selected[k]['ages'] for k in ROLES]
        x = policy.features(ref['q'][:n+1])
        received = job.deliver(np.array(ref['u']), delay)[:n]
        y = np.cumsum(received*limits[0, :5], axis=0)
        all_x.append(x)
        all_y.append(y)
        for k, a in enumerate(r['outcomes']):
            assert a['q'][:n+1] == ref['q'][:n+1] and a['u'][:r['lead']] == issued.tolist()
            assert a['delivered'] == job.digest_array(job.deliver(np.array(a['u']), delay))
            if k not in r['new']:
                assert r['group'] == 'original' and a in prev['outcomes']
        length = min(len(a['q']) for a in r['outcomes'])
        assert length > r['lead']
        r['actions'] = selected
        r['delay'] = delay
        for a in r['outcomes']:
            assert (a['legal'] and a['hit'] and all(isinstance(v, bool) for v in a['shifts'])
                    or not a['legal'] and a['shifts'] == [None, None])
            a['stable'] = a['legal'] and all(a['shifts'])
            u = np.array(a['u'])[:length-1]
            measured = score.motion(np.diff(a['q'][:length], axis=0))
            measured['variation'] *= 60
            for key in ('power', 'jerk'):
                measured[key] *= 60**2
            a['motion'] = dict(issued=score.motion(u), measured=measured)
    return diagnostic(np.vstack(all_x), np.vstack(all_y), full, mono)


def counts(rows):
    totals = {}
    for role in ROLES:
        actions = [r['actions'][role] for r in rows]
        exact = np.stack([r['delay'] == a['ages'] for r, a in zip(rows, actions, strict=True)])
        totals[role] = dict(**{k: sum(a[k] for a in actions) for k in ('hit', 'legal', 'stable')},
                            exact=exact.sum(axis=0).tolist(), all_exact=int(exact.all(axis=1).sum()),
                            changes=sum(r['actions']['raw']['u'] != a['u']
                                        for r, a in zip(rows, actions, strict=True)),
                            motor={k: score.aggregate([a['motion'][k] for a in actions])
                                   for k in ('issued', 'measured')},
                            raw_vs={k: score.paired(rows, 'raw', role, k) for k in ('legal', 'stable')})
    return dict(n=len(rows), roles=totals)


def analysis(rows, original, full, mono):
    diagnosis = inspect(rows, original, full, mono)
    whole = counts(rows)
    group = rows[0]['group']
    if group == 'original':
        assert group == rows[-1]['group']
    phases = {}
    for phase in sorted(set(r['phase'] for r in rows)):
        phases[phase] = counts([r for r in rows if r['phase'] == phase])
    phases['opening'] = counts([r for r in rows if r['leg'] == 1])
    onset = []
    for i, r in enumerate(rows):
        if i == 0 or r['phase'] != rows[i-1]['phase']:
            age = 0
        age += 1
        onset.append(age)
    for key, select in [('first', lambda i: i == 1), ('early', lambda i: i <= 5),
                        ('later', lambda i: i > 5)]:
        sample = [r for r, a in zip(rows, onset, strict=True) if select(a)]
        if sample:
            phases[key] = counts(sample)
    def ahead(against):
        return len(rows) == 228 and all(whole['roles'][k]['raw_vs'][m]['trimmed'] > 0
            for k in against for m in ('legal', 'stable'))
    return dict(diagnosis=diagnosis, all=whole, groups=phases,
                timing=ahead(['one', 'two', 'pooled']), memory=ahead(['prefix', 'reset']),
                new_trajectories=sum(len(r['new']) for r in rows),
                native_grades=sum(1+2*int(r['outcomes'][j]['legal']) for r in rows for j in r['new']))


def main():
    data = score.read(challenge.OUT)
    assert all(job.digest(p) == digest for p, digest in data['pins'].items())
    original = score.read(job.TRIALS)
    full = np.array(original['weights'])
    mono, x, y = challenge.diagonal(list(job.practice(score.read(job.PRACTICE)['games'])))
    assert np.array_equal(mono, data['mono'])
    result = dict(practice=diagnostic(x, y, full, mono))
    for mode in ('original', 'alternating'):
        rows = [r for r in data['rows'] if r['group'] == mode]
        if rows:
            stats = analysis(rows, original, full, mono)
            result[mode] = stats
            print(mode, stats['all']['n'], stats['timing'], stats['memory'])
            for k, v in stats['all']['roles'].items():
                print(k, v['all_exact'], v['legal'], v['stable'], v['changes'],
                      sum(v['motor']['measured']['rapid']), v['raw_vs']['legal']['trimmed'])
    result.update(cpu=process_time(), pins={str(p.resolve().relative_to(Path.cwd())): job.digest(p)
                  for p in (Path(__file__), challenge.OUT, Path(score.__file__))})
    with REPORT.open('x') as stream:
        json.dump(result, stream, separators=(',', ':'), allow_nan=False)
        stream.write('\n')
    print(process_time())


if __name__ == '__main__':
    main()
