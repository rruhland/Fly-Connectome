"""Measure how often a learned repair would have a nearby use on a later launch."""
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial.distance import cdist

from . import tt1046_clock_support as S
from . import tt1130_crossed_swings as X
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1131_practice_recurrence')


def pair_rates(rows, radius):
    pairs = [p for r in rows for p in r['pairs']]
    near = np.array([p['distance'] <= radius for p in pairs])
    y = np.array([p['legal'] for p in pairs])
    return {k: dict(n=int(mask.sum()), legal=y[mask].sum(0).tolist())
            for k, mask in [('near', near), ('far', ~near)]}


def count(targets, distances, paid, radius):
    mask = distances <= radius
    wins = (mask & paid).sum(axis=1)
    faults = (mask & ~paid).sum(axis=1)
    return dict(n=int(targets.sum()), with_win=int(sum(targets & (wins>0))),
                with_five_wins=int(sum(targets & (wins>=5))),
                with_fault=int(sum(targets & (faults>0))),
                fault_only=int(sum(targets & (faults>0) & (wins==0))),
                with_five_if_repaired=int(sum(targets & (wins+faults>=5))),
                neither=int(sum(targets & (wins+faults==0))))


def inspect(rows, baseline, previous, verdicts, cutoff):
    """The three archives are nested. No game supplies its own launch."""
    bank = baseline + previous + rows
    flight = np.stack([r['6'][:6] for r in bank])
    ids = np.array([r['launch'] for r in bank])
    paid = np.array([r['paid'] for r in bank])
    current = np.arange(len(bank)-len(rows), len(bank))
    distances = cdist(flight[current], flight)
    unusual = np.partition(distances[:, :1529], 4, axis=1)[:, 4] > cutoff
    assert [(r['launch'], r['leg'], r['paid']) for r, f in zip(rows, unusual) if f] == [
        (r['launch'], r['leg'], r['paid']) for r in verdicts]
    distances[ids[current, None] == ids] = np.inf
    distances[np.arange(len(bank)) >= current[:, None]] = np.inf
    faults = ~paid[current]
    recoverable = np.zeros(len(rows), bool)
    recoverable[unusual] = [any(any(p['legal']) for p in r['pairs']) for r in verdicts]
    result = {}
    for factor in (.5, 1., 1.5):
        radius = cutoff * factor
        labels = pair_rates(verdicts, radius)
        samples = {}
        for name, end in [('standard', len(baseline)), ('earlier_rosters', int(current[0])),
                          ('including_prior_launches', len(bank))]:
            stats = {}
            for kind, mask in [('fault', faults), ('novel_fault', faults & unusual),
                               ('novel_win', ~faults & unusual), ('all_win', ~faults),
                               ('unsolved', faults & unusual & ~recoverable)]:
                stats[kind] = count(mask, distances[:, :end], paid[:end], radius)
            samples[name] = stats
        result[str(factor)] = dict(radius=radius, crossed=labels, counts=samples)
    return result


def run():
    ROOT.mkdir(exist_ok=True)
    data, pins = S.public_rows()
    path = S.ROOT / 'summary.json'
    assert _read(path)['pins'] == pins
    baseline = data['base'] + data['standard']
    cutoff = _read(path)['thresholds']['all']
    assert _hash(X.TRIALS) == _read(X.ROOT/'summary.json')['trials']
    prior = data['practice'][:]
    studies = {}
    for name, cohort in [('TT969+6', data['mixed']), ('TT994+6', data['tt994'])]:
        verdicts = _read(X.TRIALS)[name]
        studies[name] = inspect(cohort, baseline, prior, verdicts, cutoff)
        prior += cohort
        item = studies[name]['1.0']
        print(name, item['crossed'], item['counts']['including_prior_launches'], flush=True)
    files = [Path(__file__), path, X.TRIALS, X.ROOT/'summary.json']
    pins.update({str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files})
    _write(ROOT / 'summary.json', dict(pins=pins, cutoff=cutoff, studies=studies,
        cpu=process_time(), method='Exploratory recurrence counts. TT988 optical coordinates at +6. '
        'Exclude any examples from the same launch and all later responses. Start with TT905, '
        'then TT957, TT969 prior and TT994 prior in order. No other experience counted. '
        'Use the TT988 95th percentile fifth-neighbor distance from TT905 for counting any '
        'earlier observations in a ball and for stratifying TT1130 donor labels. Include one '
        'half and one and a half times that radius as sensitivity checks. Reclassifying all '
        'earlier faults as wins measures additional nearby training opportunities without '
        'changing observed flights. It cannot predict the reward from any such repair.'))


if __name__ == '__main__':
    run()
