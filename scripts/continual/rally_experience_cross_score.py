"""CL1888. Separate the size and sign of forecast errors from launch order."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import rally_experience as p, rally_experience_cross as study
from .rally_reuse_screen import digest, pins, read


def stream(rows, level):
    k = 3*study.LEVELS.index(level)
    for row in rows:
        yield dict(game=row['game'], leg=row['leg'], bias=study.shift(level, row['game']),
                   distances=row['distances'][k:k+3], wins=[row['wins'][k:k+3]],
                   hits=row['hits'][k:k+3])


def grade(rows, curve, level):
    cases = list(stream(rows, level))
    roles = (*p.ROLES, 'supplied')
    histories = {name: list(p.history(cases, curve, name, 'stress')) for name in roles}
    awards = {name: np.array([a['legal'] for a in h], int) for name, h in histories.items()}
    report = {}
    for name, h in histories.items():
        act = [a['index'] for a in h]
        y = awards[name]
        delta = y-awards['frozen']
        diffs = {}
        for ref in ('frozen', 'reset'):
            d = y-awards[ref]
            game = np.bincount([r['game'] for r in cases], weights=d)
            diffs[ref] = dict(net=int(d.sum()), omit_best=int(d.sum()-max(0, game.max())))
        leg = np.array([r['leg'] for r in cases])
        report[name] = dict(legal=int(y.sum()), decisions=act,
                            hits=sum(r['hits'][i] for r, i in zip(cases, act, strict=True)),
                            gained=int((delta > 0).sum()), lost=int((delta < 0).sum()),
                            aligned=sum(i == a['index'] for i, a in zip(act, histories['supplied'], strict=True)),
                            first=int(y[leg == 1].sum()), first_five=int(y[leg <= 5].sum()), vs=diffs)
    return report


def main():
    if study.REPORT.exists():
        raise FileExistsError(study.REPORT)
    data = read(study.TRIALS)
    assert all(digest(f) == h for f, h in data['pins'].items())
    base = read(p.TRIALS)
    reference = json.loads(p.REPORT.read_text())
    assert digest(p.TRIALS) == reference['pins'][str(p.TRIALS)]
    curve = p.practice(base['rows'])
    records = {}
    for panel in (914, 1102):
        rows = [r for r in data['rows'] if r['panel'] == panel]
        if not rows:
            continue
        orig = [r for r in base['rows'] if r['panel'] == panel]
        level = 60 if panel == 914 else -40
        for row, a, b in zip(rows, stream(rows, level), orig[:len(rows)], strict=True):
            assert len(row['wins']) == len(row['hits']) == 12
            assert not np.any(np.asarray(row['wins']) & ~np.asarray(row['hits']))
            assert a['bias'] == b['bias'] and a['wins'][0] == b['wins'][0][:3]
            assert (a['game'], a['leg']) == (b['game'], b['leg'])
        scores = {dx: grade(rows, curve, dx) for dx in study.LEVELS}
        issued = reference['panels'][str(panel)]['stress']['trajectory']
        assert scores[level]['carry']['decisions'] == [a['index'] for a in issued[:len(rows)]]
        records[panel] = dict(n=len(rows), scores=scores)
        for dx, r in scores.items():
            print(panel, len(rows), dx, {name: a['legal'] for name, a in r.items()})
    assert data['checks'] == 12*sum(r['n'] for r in records.values())
    results = dict(records=records, checks=data['checks'], native_cpu=data['cpu'],
                   pins=pins({study.TRIALS, p.REPORT, Path(__file__)}), cpu=process_time())
    with study.REPORT.open('x') as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
