"""How many distinct practice flights might reach the neighborhood of a later fault?"""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

ROOT = Path('artifacts/tt1132_practice_axes')
OBS = Path('artifacts/tt988_public_support/observations.json.gz')
OLD = Path('artifacts/tt1037_practice_cuts/public.npz')
NEW = Path('artifacts/tt1005_stroke_observations/approaches.npz')
FUTURE = Path('artifacts/tt1021_unusual_referee/protocol.json')
TRIALS = Path('artifacts/tt1130_crossed_swings/trials.json.gz')
CUT = np.array([1.3, .055, .045, .85, .8, 1.1])
MODES = ['center', 'xy', 'xv', 'yv', 'xyv']


def read(f):
    return json.loads(gzip.decompress(f.read_bytes()) if f.suffix == '.gz' else f.read_bytes())


def views(optical, x=0., y=0., v=0.):
    """Resolve a pending table bounce first, then perturb that free-flight segment."""
    a = np.asarray(optical, dtype=float).copy()
    assert np.all(a[:, 4] < -.85)
    before = (a[:, 5] < -1.) & (a[:, 2] < 1.10)
    vz = a[:, 5]
    bounce = np.maximum(0., (vz + np.sqrt(np.maximum(0., vz*vz+19.62*(a[:, 2]-.78))))/9.81)
    bounce[~before] = 0.
    a[before, :2] += bounce[before, None] * a[before, 3:5]
    a[before, 2] = .78
    a[before, 3:5] *= .91
    a[before, 5] = -.88 * (a[before, 5] - 9.81*bounce[before])
    t = (-1.53 - a[:, 1] - y)/a[:, 4]
    assert np.all(t > 0.)
    return np.stack([60*(t+bounce), a[:, 0]+x+a[:, 3]*t, a[:, 2]+(a[:, 5]+v)*t-4.905*t*t,
                     a[:, 3], a[:, 4], a[:, 5]+v-9.81*t], axis=1)/CUT


def grid(mode):
    step = np.arange(-3, 4)
    axes = [step*d if letter in mode else np.zeros(1) for letter,d in zip('xyv', [.015,.015,.1])]
    return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1,3)


def supports(source, targets, radius, mode):
    """One vote per original approach even when multiple shifts match a target."""
    distance = np.full((len(targets), len(source)), np.inf)
    for x,y,v in grid(mode):
        delta = targets[:, None, :] - views(source, x, y, v)[None, :, :]
        np.minimum(distance, np.einsum('ijk,ijk->ij', delta, delta), out=distance)
    return distance <= radius**2


def tally(availability, launches, faults):
    enough = np.sum(availability, axis=1)
    unique = np.array([len(np.unique(launches[mask])) for mask in availability])
    return dict(one=int(sum((enough > 0) & faults)), three=int(sum((enough >= 3) & faults)),
                five=int(sum((enough >= 5) & faults)), five_launches=int(sum((unique >= 5) & faults)),
                win_one=int(sum((enough > 0) & ~faults)), counts=enough.tolist())


def run():
    ROOT.mkdir(exist_ok=True)
    p = read(FUTURE)
    radius = p['cutoff']
    data = read(OBS)
    trials = read(TRIALS)
    past = [[r for r in data[k] if r['6-6'] > radius] for k in ('practice','mixed')]
    future = [dict(leg=c['k'], paid=c['paid'], **{'6': c['key']}) for b in p['jobs'] for c in b['cases']]
    with np.load(OLD) as old, np.load(NEW) as new:
        sources = [old['observations'][:, 7, :6], new['public'][:, -1, :6]]
    for rows, optical in zip(past, sources, strict=True):
        np.testing.assert_allclose(views(optical), np.array([r['6'][:6] for r in rows]), rtol=0, atol=1.e-12)
    stats = {}
    for i, (name, targets) in enumerate([('TT969+6', past[1]), ('TT994+6', future)]):
        prior = past[0] + (past[1] if i else [])
        optical = np.concatenate(sources[:i+1])
        bank = np.array([r['launch'] for r in prior])
        paid = np.array([r['paid'] for r in prior])
        labels = trials[name]
        assert [(r['leg'], r['paid']) for r in targets] == [(r['leg'], r['paid']) for r in labels]
        assert not set(bank).intersection(r['launch'] for r in labels)
        keys = np.array([r['6'][:6] for r in targets])
        faults = ~np.array([r['paid'] for r in labels])
        study = dict(source=len(prior), source_wins=int(paid.sum()), n=len(targets),
                     faults=int(faults.sum()), modes={})
        for mode in MODES:
            match = supports(optical, keys, radius, mode)
            if mode == 'center':
                assert (match & paid).any(1).tolist() == [
                    r['pairs'][0]['distance'] <= radius for r in labels]
            study['modes'][mode] = dict(variants=len(grid(mode)),
                wins=tally(match & paid, bank, faults), all=tally(match, bank, faults))
        stats[name] = study
        print(name, {k: [list(v[s].values())[:4] for s in ['wins','all']]
                     for k,v in study['modes'].items()})
    src = Path(__file__).parent
    files = [Path(__file__), OBS, OLD, NEW, FUTURE, TRIALS]
    files += [src/f for f in ['tt736_phase_field.py','tt813_bounce_transfer.py','so101_phase.py']]
    pins = {str(f.resolve().relative_to(Path.cwd())): sha256(f.read_bytes()).hexdigest() for f in files}
    report = dict(pins=pins, radius=radius, cpu=process_time(), stats=stats,
        method='Only early TT988 unusual +6 records in earlier mixed cohorts. Keep one vote '
        'per original approach, even across the grid. Exclude overlaps at launch level. '
        'Use projected crossing features to screen optical neighborhood coverage alone. '
        'Repeat the TT813 then TT736 transformation, verifying against every unshifted '
        'TT988 record. In the free segment after any pending optical bounce, consider '
        'horizontal offsets x,y of ±45 mm and vertical velocity v of ±0.30 m/s. The latter '
        'shifts height by 45 mm at 150 ms. Equal 7x7 grids for two axes, plus all 343 '
        'three-axis variations. No simulated contact, motor outcome or fresh claim.')
    (ROOT/'summary.json').write_text(json.dumps(report, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    run()
