"""CL1795. Separate the historical exposure tests from actual fallback use."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

from . import side_realism as test
from .side_realism import ROOT


def evaluate(seed, j, record, condition, role):
    observations = record['cameras'][condition]
    actual = observations['genuine']
    data = actual[role]
    mark = data and data['mark']
    error = None
    if mark and record['truth']:
        error = float(np.linalg.norm(np.subtract(mark['center'], record['truth']))/data['radius'])
    drift = None
    if mark and data['area'] is not None:
        drift = float((np.sqrt(mark['area'])-np.sqrt(data['area']))*data['radius'])
    neg = [k for k in observations if k != 'genuine']
    raw_neg = [k for k in neg if observations[k]['raw'] is not None]
    hits = [k for k in neg if test.accepts(observations[k][role])]
    fallback = [k for k in hits if k not in raw_neg and not record['removed']]
    return dict(seed=seed, frame=j, held=seed >= 178425,
                eligible=not record['removed'], blank=actual['raw'] is None,
                accepted=test.accepts(data), candidate=bool(mark),
                drift=drift, error=error, hits=hits, fallback=fallback,
                raw_hits=raw_neg)


def counts(rows):
    records = [r for r in rows if r['accepted']]
    good = [r for r in records if r['error'] is not None and r['error'] <= .5]
    errors = [r['error'] for r in rows if r['error'] is not None]
    drift = [r['drift'] for r in rows if r['drift'] is not None]
    def hist(key):
        return dict(Counter(k for r in rows for k in r[key]))
    def identify(group):
        return [[r['seed'], r['frame']] for r in group]
    return dict(n=len(rows), raw_blanks=sum(r['blank'] for r in rows),
                candidates=sum(r['candidate'] for r in rows), accepted=len(records),
                correct=len(good), wrong=len(records)-len(good), correct_keys=identify(good),
                abs_error_r=median(errors) if errors else None,
                radius_drift_px=median(drift) if drift else None, radius_comparisons=len(drift),
                substitutions=hist('hits'), raw_substitutions=hist('raw_hits'),
                fallback_substitutions=hist('fallback'))


def report(rows):
    drops = [r for r in rows if not r['held']]
    held = counts([r for r in rows if r['held']])
    primary = counts([r for r in drops if r['frame'] == 1 and r['seed']-178401 in test.LOSSES])
    adjacent = counts([r for r in drops if r['frame'] == 2 and r['seed'] in (178423, 178424)])
    available = [r for r in drops if r['eligible']]
    blanks = counts([r for r in available if r['blank']])
    whole = counts(drops)
    passed = (primary['correct'] >= 4 and not primary['wrong'] and not primary['substitutions']
              and not adjacent['wrong'] and not adjacent['substitutions']
              and not held['accepted'] and not held['substitutions']
              and not whole['substitutions'].get('empty'))
    return dict(passive=passed, primary=primary, adjacent=adjacent, drops=whole,
                available=counts(available), actual_blanks=blanks, held=held, rows=rows)


def main():
    start = process_time()
    files = [Path(__file__), Path(test.__file__), test.PLAN]
    assert test.digest(test.PLAN) == test.LOCK
    data = {scene: {role: [] for role in test.ROLES} for scene in test.SCENES}
    cpu = 0.
    colors = set()
    for i in test.CASES:
        path = ROOT/f'trial-{i}.json'
        files.append(path)
        saved = json.loads(path.read_bytes())
        assert saved['i'] == i and saved['seed'] == 178401+i
        assert len(saved['records']) == 3
        assert all(test.digest(p) == sig for p, sig in saved['pins'].items())
        cpu += saved['cpu']
        colors.add(tuple(saved['fixed']))
        for j, record in enumerate(saved['records']):
            assert not record['removed'] or j == 0
            for scene in test.SCENES:
                assert set(record['cameras'][scene]) == {'genuine', 'empty', 'still', 'left', 'right'}
                for role in test.ROLES:
                    data[scene][role].append(evaluate(saved['seed'], j, record, scene, role))
    assert len(colors) == 1
    reports = {}
    for scene, roles in data.items():
        reports[scene] = {key: report(rows) for key, rows in roles.items()}
        for key, d in reports[scene].items():
            print(scene, key, d['passive'], d['primary'], flush=True)
    out = dict(reports=reports, robust=all(s['local']['passive'] for s in reports.values()),
               fixed=colors.pop(), pins=test.pins(files), simulation_cpu=cpu,
               cpu=cpu+process_time()-start)
    with (ROOT/'results.json').open('x') as f:
        f.write(json.dumps(out, allow_nan=False, separators=(',', ':'))+'\n')
    print(out['cpu'], flush=True)


if __name__ == '__main__':
    main()
