"""Offline accounting for shared history and remaining errors in mixed games."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

BASE = Path('artifacts')
ROOT = BASE / 'tt1405_mixed_budget'
SOURCES = ('tt1286_court_games', 'tt1355_mixed_spin', 'tt1366_spin_games', 'tt1391_chop_games')
TARGET = 1 - .5 ** (1 / 29)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def family(onset):
    x, y, _, vx, vy, _ = onset
    if vy < -4.25:
        projected = x + vx * (-1.53 - y) / vy
        if projected < -.20:
            return 'left'
        if projected > .20:
            return 'right'
    return 'other'


def point_rows(point, slot, panel):
    events = point['events']
    earlier = []
    for k, (w, credit) in enumerate(zip(point['windows'], point['credit'], strict=True)):
        # Limit the search to this approach, including misses and nonstandard terminals.
        releases = [i for i, e in enumerate(events) if e.get('collider') == 'rival_racket']
        start = releases[k]
        stop = releases[k + 1] if k + 1 < len(releases) else len(events)
        bounce = next(i for i in range(start, stop) if events[i]['kind'] == 'bounce')
        assert events[bounce]['side'] == 1
        tail = events[bounce + 1:stop]
        touch = any(e['kind'] == 'contact' and e['side'] == 1 for e in tail)
        out = next((e['velocity'] for e in tail if e.get('collider') == 'learner_racket'), None)
        x = w['ticks'][0]['x']
        group = family(x)
        yield dict(panel=panel, slot=slot, launch=point['card']['id'], point=point['point_index'],
                   leg=k, paid=credit['legal'], family=group, previous=earlier.copy(),
                   touched=touch, steep=bool(out and out[2] > 4 and out[1] < 2.5),
                   onset=x, packet=digest([w['pre'], w['ticks'][0]]), memory=w['memory'],
                   prefix=digest([point['shot'], events[:bounce + 1]]))
        if k:
            earlier.append(group)


def collapse(rows):
    seen = {}
    for r in rows:
        old = seen.setdefault(r['prefix'], r)
        for key in ('packet', 'paid', 'family', 'steep', 'touched', 'previous'):
            assert old[key] == r[key], key
    return list(seen.values())


def count(rows):
    return [sum(r['paid'] for r in rows), len(rows)]


def budget(rows):
    """Idealize one free opening and condition the other 28 returns on later exposure."""
    result = {}
    for name, solved in [('none', ()), ('left', ('left',)), ('both', ('left', 'right'))]:
        failed = [r for r in rows if not r['paid'] and r['family'] not in solved]
        first, later = [[r for r in rows if (r['leg'] == 1) == flag] for flag in (True, False)]
        q1, q2 = [sum(r in failed for r in group) / len(group) for group in (first, later)]
        result[name] = dict(remaining=len(failed), first_fault=q1, later_fault=q2,
                            modeled_survival=(1 - q1) * (1 - q2) ** 28,
                            later_budget=max(0., 1 - (.5 / (1 - q1)) ** (1 / 28)) if q1 < .5 else None)
    return result


def report(rows):
    earned = [r for r in rows if r['leg']]
    wings = [r for r in earned if r['family'] != 'other']
    return dict(openings=count([r for r in rows if not r['leg']]),
                opening_wings=count([r for r in rows if not r['leg'] and r['family'] != 'other']),
                earned=count(earned), first=count([r for r in earned if r['leg'] == 1]),
                first_wing=count([r for r in wings if all(g == 'other' for g in r['previous'])]),
                repeated_wing=count([r for r in wings if any(g != 'other' for g in r['previous'])]),
                following_wing=count([r for r in earned if r['previous'] and r['previous'][-1] != 'other']),
                families={g: dict(all=count(group), steep=count([r for r in group if r['steep']]),
                                  touched=count([r for r in group if r['touched']]))
                          for g in ('left', 'right', 'other')
                          for group in [[r for r in earned if r['family'] == g]]},
                budget=budget(earned))


def compare(rows, pins):
    """Test whether higher speed enriches faults, and check known TT1389 treatment gains."""
    def read(path):
        raw = path.read_bytes()
        pins[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)

    starts = read(BASE / 'tt1385_low_starts/summary.json')['rows']
    trials = read(BASE / 'tt1389_native_direction/summary.json')['rows']
    seen = {r['prefix']: r for r in rows if r['leg']}
    witness = []
    for s, r in zip([s for s in starts if s['group'] != 'train'], trials, strict=True):
        assert s['launch'] == r['launch'] and s['paid'] == r['prior']
        point = read(Path(s['f']))['points'][s['j']]
        y = list(point_rows(point, s['i'], str(s['panel'])))[s['k']]
        assert y['onset'] == s['onset'] and y['paid'] == r['prior']
        witness.append(dict(y, changed=r['live'][1], shared=y['prefix'] in seen))
    result = {}
    for threshold in [4.25, 4.5, 4.75, 5., 5.25]:
        def select(data):
            return [r for r in data if r['family'] != 'other' and r['onset'][4] < -threshold]

        candidates = select(witness)
        selected = select(seen.values())
        result[str(threshold)] = dict(earned=count(selected),
            launches=len({r['launch'] for r in selected}),
            opening=count(select([r for r in rows if not r['leg']])),
            known=count(candidates), saved=sum(r['changed'] and not r['paid'] for r in candidates),
            lost=sum(r['paid'] and not r['changed'] for r in candidates))
    return dict(thresholds=result, witness=witness)


def build():
    pins, panels, rows = {}, {}, []
    for source in SOURCES:
        panel = source[:6]
        records, scores = [], []
        for slot in range(12):
            path = BASE / source / f'prior-{slot:02}.json.gz'
            raw = path.read_bytes()
            pins[str(path)] = hashlib.sha256(raw).hexdigest()
            game = json.loads(gzip.decompress(raw))
            assert game['index'] == slot and game['complete']
            start = [r for point in game['points'] for r in point_rows(point, slot, panel)]
            assert count(start) == [game['returns'], game['returns'] + 1]
            records.extend(start)
            scores.append(game['returns'])
        panels[panel] = dict(report(records), median=median(scores), scores=scores)
        rows.extend(records)
    unique = collapse(rows)
    earned = [r for r in rows if r['leg']]
    multiplicity = Counter(r['prefix'] for r in earned)
    return dict(comparison=compare(unique, pins), pins=pins, panels=panels, pooled=report(rows), distinct=report(unique),
                earned_repeats={str(k): n for k, n in Counter(multiplicity.values()).items()},
                uniform_fault_budget=TARGET, rows=rows)


if __name__ == '__main__':
    ROOT.mkdir(exist_ok=True)
    (ROOT / 'summary.json').write_text(json.dumps(build(), indent=2) + '\n')
