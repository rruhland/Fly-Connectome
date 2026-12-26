"""CL1517. Verify matched impacts and quantify the third contact budget."""
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import contact_budget as study
from .contact_budget import PREFIX, ROOT, pins, archive

NAMES = ('archive', *study.SEARCH)
GRID = list(range(62, 85))


def statistics(rows, law, i):
    h = np.array([r[law]['hits'] for r in rows])[:, :, i]
    n = np.array([r[law]['runs'] for r in rows])[:, :, i]
    base = np.array([r['ordinary']['runs'] for r in rows])[:, :, 0]
    raw = np.array([r[law]['raw'] for r in rows])[:, :, i]
    output = {}
    for key, limit in [('nominal', 1), ('spin', 3), ('all', 6)]:
        x = n[:, :limit].min(1)
        initial = base[:, :limit].min(1)
        inside = np.max(h[:, :limit, 1:3, 2], axis=(1, 2)) <= .066
        output[key] = dict(total=int(x.sum()), each=x.tolist(), first=x[::3].tolist(),
            reached=[int(sum(x >= j)) for j in (1, 2, 3, 4, 8)],
            second_gain=int(sum((x >= 1) & (initial < 1))), second_loss=int(sum((x < 1) & (initial >= 1))),
            centered=int(sum((x >= 2) & inside)))
    output.update(after=int(sum(raw[:, 0]-n[:, 0])), third=int(sum(h[:, 0, 2, 3] > 0)),
                  first_speed=round(float(np.median(h[:, 0, 0, 0]))*1000, 2),
                  first_rise=round(float(np.median(h[:, 0, 0, 1]))*1000, 2),
                  powered_open=[r['seed'] for r, a in zip(rows, h) if a[0, 0, 0] > .05 and a[0, 0, 1] >= .045])
    return output


def motion(rows, i):
    stats = [r['motion'][i] for r in rows]
    out = dict(hold=median(a['hold_deg'] for a in stats))
    for key in ('issued', 'measured'):
        samples = [a[key] for a in stats]
        out[key] = dict(speed=median(a['speed'] for a in samples),
            jerk=median(a['jerk_per_speed'] for a in samples),
            turns=sum(a['reversals'] for a in samples), rapid=sum(a['rapid'] for a in samples))
    return out


def replay(call, r, item):
    assert item['seed'] == r['seed']
    tapes = np.array(item['commands'])
    assert np.array_equal(tapes[0], r['commands'][0])
    for k, u in zip(study.SEARCH, tapes[1:], strict=True):
        study.check(r, u, k)
    h = np.stack([call(p, tapes) for p in archive.conditions(r, np.array(r['original']))])
    for i in range(len(tapes)):
        study.matching(np.array(item['ordinary']['hits'])[:, i], h[:, i], 3)
    return h


def grid(fork, raw, rows):
    data = []
    code = fork.source()
    for e in GRID:
        changed = code.replace('s.elastic', f'(count>=2?{e/100:.2f}:s.elastic)')
        with (patch.object(fork, 'source', lambda: changed) if e > 62 else nullcontext()), fork.runtime() as run:
            values = []
            for r, item in zip(raw, rows, strict=True):
                h = replay(run, r, item)
                if e in (62, 84):
                    key = 'ordinary' if e == 62 else 'third'
                    np.testing.assert_array_equal(h[:, :, :5], item[key]['hits'])
                    np.testing.assert_array_equal(study.counts(h, item['deadline']), item[key]['runs'])
                values.append(study.counts(h, item['deadline']).min(axis=0).tolist())
            data.append(values)
    return np.array(data)


def thresholds(data):
    eligible = data >= 2
    first = [next((e for e, ok in zip(GRID, col) if ok), None) for col in eligible.T]
    return dict(first=first, total=eligible.sum(axis=1).tolist(),
                losses=int(np.count_nonzero(eligible[:-1] & ~eligible[1:])))


def main():
    from . import sliding_impact as fork
    primary = ROOT/'results.json'
    trial = json.loads(primary.read_bytes())
    assert pins([Path(k) for k in trial['pins']]) == trial['pins']
    rows = trial['rows']
    raw = json.loads(PREFIX.read_bytes())['panels']['CL1508']['rows'][:len(rows)]
    data = grid(fork, raw, rows)
    with study.changed(fork, 2) as run:
        for r, item in zip(raw, rows, strict=True):
            h = np.stack([run(p, item['commands']) for p in archive.conditions(r, np.array(r['original']))])
            np.testing.assert_array_equal(h[:, :, :5], item['second']['hits'])
            np.testing.assert_array_equal(study.counts(h, item['deadline']), item['second']['runs'])
    costs = {name: motion(rows, i) for i, name in enumerate(NAMES)}
    stats = {key: {name: statistics(rows, key, i) for i, name in enumerate(NAMES)}
             for key in ('ordinary', 'second', 'third')}
    shortfall = {name: thresholds(data[:, :, i]) for i, name in enumerate(NAMES)}
    for i, name in enumerate(NAMES):
        print(name, stats['second' if i == 4 else 'ordinary'][name], costs[name], shortfall[name])
    sources = [primary, Path(__file__), ROOT/'FOLLOWUP.md']
    with (ROOT/'summary.json').open('x') as f:
        json.dump(dict(stats=stats, motion=costs, threshold=shortfall, grid=GRID,
                       worst=data.tolist(), cpu=archive.cpu_time(), pins=pins(sources)), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
