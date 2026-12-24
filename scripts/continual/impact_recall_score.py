"""CL882. Test repeated, switched and restored contact estimates across different launches."""
from pathlib import Path
from time import process_time

import numpy as np

from . import impact_recall as job, impact_readout as sensor
from .impact_recall import audit

ROOT = job.ROOT
NAMES = ('latest', 'fixed', 'first', 'last_speed', 'opposite')


class Response:
    def __init__(self):
        self.latest = self.first = 1.9
        self.last_speed = None

    def predict(self, speed, incoming):
        approach = speed-incoming
        fixed = incoming+1.90*approach
        return dict(latest=incoming+self.latest*approach, fixed=fixed,
                    first=incoming+self.first*approach,
                    last_speed=fixed if self.last_speed is None else self.last_speed)

    def observe(self, reading):
        if reading is not None:
            self.latest = reading['ratio']
            if self.last_speed is None:
                self.first = self.latest
            self.last_speed = reading['outgoing']


def stream(rows, mirror):
    state = Response()
    opposite = Response()
    records = []
    previous = None
    for i, row in enumerate(rows):
        mode = int(mirror) ^ int(i in (2, 3))
        k, other = ('stock', 'medium')[::1-2*mode]
        measurement = row[k]['measurement']
        errors = None
        if measurement is not None:
            x = (measurement['speed'], measurement['incoming'])
            pred = state.predict(*x)
            pred['opposite'] = opposite.predict(*x)['latest']
            errors = {n: abs(pred[n]-measurement['outgoing']) for n in NAMES}
        records.append(dict(id=row['id'], index=i, material=k, errors=errors, prior=previous))
        state.observe(measurement)
        opposite.observe(row[other]['measurement'])
        previous = None if measurement is None else ('win' if row[k]['won'] else 'fault')
    return records


def metrics(rows):
    errors = [r['errors'] for r in rows if r['errors'] is not None]
    result = dict(n=len(rows), visible=len(errors))
    for name, f in [('mae', np.mean), ('median', np.median)]:
        result[name] = {k: float(f([e[k] for e in errors])) if errors else None for k in NAMES}
    return result


def analyze(rows):
    complete = [r for r in rows if all(r[k]['measurement'] for k in job.source.LEVELS)]
    ordered = sum(r['stock']['measurement']['ratio'] > r['medium']['measurement']['ratio'] for r in complete)
    schedule = [s for i in range(0, 24, 6) for m in (False, True) for s in stream(rows[i:i+6], m)]
    subsets = {k: metrics([r for r in schedule if r['index'] in indices])
               for k, indices in [('start', [0]), ('repeat', [1, 3, 5]), ('switch', [2]),
                                  ('restore', [4]), ('all', range(6))]}
    for k in ('win', 'fault'):
        subsets['after_'+k] = metrics([r for r in schedule if r['index'] % 2 and r['prior'] == k])
    for k in job.source.LEVELS:
        subsets[k] = metrics([r for r in schedule if r['material'] == k])
    all_err, repeat = subsets['all']['mae'], subsets['repeat']['median']
    passed = (ordered >= 18 and all(repeat['latest'] < repeat[k] for k in NAMES[1:])
              and all_err['latest'] < all_err['fixed'])
    return dict(paired=len(complete), ordered=ordered, passed=passed, subsets=subsets, schedule=schedule)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {Path(__file__), Path(job.__file__), Path(sensor.__file__), Path(job.gain.__file__),
             Path(body.__file__), body.MODEL, Path(audit.__file__), ROOT/'PROTOCOL.md'}
    origin = audit.load(job.source.ROOT/'results.json', files)
    earlier = {s['id']: s for s in origin['rows'] if s['leg'] == 0}
    cpu = 0.
    arm, shift = body.Arm(), job.source.engine.load_shift()
    rows = []
    for slot in range(4):
        d = audit.load(ROOT/f'case-{slot}.json.gz', files)
        cpu += d['cpu']
        for row in d['rows']:
            a, b = row['stock'], row['medium']
            assert a['contact'] == b['contact']
            n = a['contact'] if a['contact'] is not None else min(len(a['history']), len(b['history']))
            assert n > 0 and a['history'][:n] == b['history'][:n]
            r = dict(game=row['game'], id=row['id'], common=n)
            for k in job.source.LEVELS:
                item = row[k]
                assert item['won'] == earlier[row['id']][k]['awards'][0][0]
                measured = job.observe(arm, shift, item['history'])
                assert measured == item['measurement']
                r[k] = dict(measurement=measured, won=item['won'])
            rows.append(r)
    rows.sort(key=lambda r: r['game'])
    assert [r['game'] for r in rows] == list(range(24)) and {r['id'] for r in rows} == set(earlier)
    result = analyze(rows)
    print(result['paired'], result['ordered'], result['passed'], result['subsets'])
    result.update(rows=rows, cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())): audit.digest(p) for p in files})
    job.old._write(ROOT/'results.json', result)


if __name__ == '__main__':
    report()
