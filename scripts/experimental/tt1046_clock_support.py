"""Disentangle unusual timing from unusual position at matched standard alert rates."""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import tt988_public_support as source, tt994_mixed_reflex as games
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1046_clock_support')
# The 12-vector concatenates the TT988 normalized optical cues at onset and +6.
SUBSETS = {
    'time_at_onset': [0], 'position_at_onset': [1, 2], 'all_at_onset': list(range(6)),
    'time': [6], 'position': [7, 8], 'velocity': [9, 10, 11],
    'both_times': [0, 6], 'without_time': list(range(7, 12)), 'all': list(range(6, 12)),
}


def public_rows():
    readings = source.ROOT/'observations.json.gz'
    old = _read(source.ROOT/'summary.json')
    assert _hash(readings) == old['readings']
    data = _read(readings)
    files = [Path(__file__), readings, source.ROOT/'summary.json', games.ROOT/'prior.json',
             Path(source.U.H.__file__), Path(source.U.R.__file__)]
    rows = []
    for i, h in enumerate(_read(games.ROOT/'prior.json')['files']):
        f = games.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f) == h
        files.append(f)
        for pt in _read(f)['points']:
            for k, (w, y) in enumerate(zip(pt['windows'], pt['credit'], strict=True)):
                row = dict(launch=pt['card']['id'], leg=k, paid=y['legal'])
                for j in (0, 6):
                    v = source.U.H.view(w['ticks'][j]['x'])
                    row[str(j)] = (v / source.U.R.SCALE[:6]).tolist()
                rows.append(row)
    assert len(rows) == 192 and sum(r['paid'] for r in rows) == 168
    data['tt994'] = rows
    return data, {str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files}


def distances(keys, cols):
    tree = cKDTree(keys['base'][:, cols])
    d = {name: tree.query(x[:, cols], k=5)[0][:, -1] for name, x in keys.items() if name != 'base'}
    cutoff = np.quantile(d['standard'], .95)
    return float(cutoff), {name: v > cutoff for name, v in d.items()}


def counts(flag, lost):
    return dict(attempts=int(flag.sum()), faults=int((flag & lost).sum()))


def run():
    ROOT.mkdir(exist_ok=True)
    rows, pins = public_rows()
    keys = {name: np.array([r['0'][:6] + r['6'][:6] for r in group]) for name, group in rows.items()}
    miss = {name: np.array([not r['paid'] for r in group]) for name, group in rows.items()}
    thresholds, flags = {}, {}
    for subset, cols in SUBSETS.items():
        thresholds[subset], flags[subset] = distances(keys, cols)
    report = {}
    for name in ('standard', 'practice', 'mixed', 'both', 'tt994'):
        y = miss[name]
        g = {k: f[name] for k, f in flags.items()}
        groups = {k: counts(v, y) for k, v in g.items()}
        joint = {f'{a}{b}': counts((g['both_times'] == a) & (g['position'] == b), y)
                 for a in (0, 1) for b in (0, 1)}
        report[name] = dict(n=len(y), faults=int(y.sum()), groups=groups, joint=joint)
        print(name, report[name], flush=True)
    assert report['both']['groups']['all'] == dict(attempts=98, faults=40)
    assert report['standard']['groups']['all'] == dict(attempts=73, faults=9)
    _write(ROOT/'summary.json', dict(pins=pins, subsets=SUBSETS, thresholds=thresholds, report=report))


if __name__ == '__main__':
    run()
