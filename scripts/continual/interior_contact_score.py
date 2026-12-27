"""CL1905. Score incoming shots separately from historical continuation."""
from pathlib import Path
import json

import numpy as np

from . import interior_contact_exchange as exchange
from .interior_contact_exchange import clock, native, ROOT, read, cpu, pins, digest
from .interior_contact import stable, interior, GROUPS
from .rally_reuse_score import motion

RESULT = ROOT/'results.json'


def count(t):
    return [sum(g['win'] for g in t['grades']), sum(interior(g) for g in t['grades'])]


def path(t):
    # Recovered measurements include the first cue read. Avoid counting it twice.
    return t['history'][:-1]+t.get('q', [])


def movement(rows):
    points = [[], []]
    for row in rows:
        arms = row['baseline'], row['groups']['early_front'][0]
        if any(t['reason'] for t in arms):
            continue
        n = min(*[len(path(t)) for t in arms], *[len(t['tape']) for t in arms])
        for k, t in enumerate(arms):
            points[k].append(dict(actions=t['tape'][:n-1], obs=[[0, None, q] for q in path(t)[:n]]))
    return [motion([dict(points=p)]) for p in points]


def summary(primary):
    rows = primary['rows']
    assert len(rows) == 31 and max(r['error'] for r in rows) < 1.e-7
    trial_count = 0
    for row in rows:
        assert set(row['groups']) == set(GROUPS)
        for choices in row['groups'].values():
            assert 1 <= len(choices) <= 3 and min(t['info']['cost'] for t in choices) == choices[0]['info']['cost']
            for t in choices:
                assert bool(t['reason']) == (not t['grades'])
                assert abs(np.asarray(t['tape'])).max() <= .8
                trial_count += len(t['grades'])
        trial_count += len(row['baseline']['grades'])
    assert trial_count == primary['checks']
    base = [r['baseline']['grades'][0] for r in rows]
    assert sum(g['win'] for g in base) == 22
    groups = {}
    for key in GROUPS:
        series = [r['groups'][key] for r in rows]
        first = [g[0] for g in series]
        win = [bool(t['grades']) and t['grades'][0]['win'] for t in first]
        groups[key] = dict(legal=sum(win), losses=sum(b['win'] and not w for w, b in zip(win, base)),
                           stable=sum(map(stable, first)),
                           saves=[r['i'] for r, t, b in zip(rows, first, base) if stable(t) and not b['win']],
                           any_stable=sum(any(map(stable, g)) for g in series),
                           any_saves=[r['i'] for r, g, b in zip(rows, series, base)
                                      if not b['win'] and any(map(stable, g))],
                           stopped=sum(bool(t['reason']) for g in series for t in g))
    return dict(groups=groups, baseline=sum(stable(r['baseline']) for r in rows), motion=movement(rows),
                error=max(r['error'] for r in rows))


def deadlines(primary, data):
    out = []
    for v in data['rows']:
        base = next(r for r in primary['rows'] if r['i'] == v['i'] and r['j'] == v['j'])
        t = base['groups']['early_front'][0]
        assert [v['dense']['front']['grades'][k] for k in (10, 0, 20)] == t['grades']
        row = dict(i=v['i'], j=v['j'], dense={k: count(t) for k, t in v['dense'].items()})
        if 'latest' in v:
            times = v['times']
            last = v['latest']
            passes = [k+times['start'] for k, t in enumerate(v['trials']) if stable(t)]
            assert len(v['trials']) == times['cue']-times['start']+1 and last == max(passes)
            assert v['public'][-1][1][4] > 0 and len(v['public']) == last-times['start']+1
            row.update(latest=last, passes=passes, late_dense=count(v['latest_dense']),
                       before={k: t-last for k, t in times.items()}, held=[stable(t) for t in v['held']],
                       final_outgoing=v['public'][-1][1])
        out.append(row)
    return out


def witness(record, deadline):
    out = []
    for r in record['rows']:
        i, j = r['i'], r['j']
        d = next(v for v in deadline['rows'] if v['i'] == i)
        pt = read(f'artifacts/cl1790_fresh_effort/fixed-{i}.json.gz')['game']['points'][-1]
        n = d['latest']-d['times']['start']+1
        events = r['events']
        far = next((e for e in events if e['kind'] == 'contact' and e['side'] == -1), None)
        incoming = next((e for e in events if e['kind'] == 'legal_return' and e['side'] == -1), None)
        credit = next(e for e in events if e['kind'] == 'legal_return' and e['side'] == 1)
        equal_prefix = r['seen'][:n] == d['public'] and (r['mismatch'] is None or r['mismatch'] > d['latest'])
        equal_events = [v in pt['events'] for v in (credit, far, incoming)]
        if not r['alternate']:
            assert all(equal_events) and equal_prefix
        out.append(dict(i=i, alternate=r['alternate'], exact_prefix=equal_prefix,
                        mismatch=r['mismatch'], equal_events=equal_events, award=r['award'],
                        bounce=incoming['ball'] if incoming else None))
    return out


def main():
    files = {Path(__file__), native.OUT, clock.OUT, exchange.OUT, Path('scripts/continual/rally_reuse_score.py')}
    primary, deadline, active = records = [read(k) for k in (native.OUT, clock.OUT, exchange.OUT)]
    for record in records:
        assert all(digest(k) == h for k, h in record['pins'].items())
    data = dict(**summary(primary), clocks=deadlines(primary, deadline), actual=witness(active, deadline),
                cpu=[v['cpu'] for v in records], pins=pins(files), scoring=cpu())
    with RESULT.open('x') as f:
        json.dump(data, f, indent=2)
        f.write('\n')
    print(data['groups'], data['actual'])


if __name__ == '__main__':
    main()
