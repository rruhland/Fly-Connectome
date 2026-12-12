"""Freeze a bounded archive of measured successful responses using only prior public cues."""
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial.distance import cdist

from . import tt1155_practice_archive as A

ROOT = Path('artifacts/tt1156_active_collection')
PLAN = ROOT / 'protocol.json'
SELECTED = ROOT / 'indices.npz'
SUMMARY = ROOT / 'summary.json'
REPS = 512
BUDGET = (24, 48)
SEED = 11561212
RANDOM = ('uniform', 'unusual')
FIXED = ('extreme', 'cover', 'active')
CHECK = dict(uniform=4, unusual=4, extreme=1, cover=1, active=1)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    bank = A.load(A.SUMMARY)
    assert all(A.digest(f) == h for f, h in bank['archive'].items())
    A.write(PLAN, dict(pins=A.pins([Path(__file__), A.SUMMARY, A.PUBLIC, A.MOTORS]),
        radius=bank['radius'], budgets=BUDGET, seed=SEED, repeats=REPS, comparisons=CHECK,
        method='Same TT1155 public stream for all. Collect 24 successful motor examples, '
        'one per distinct serve, with a 48-example optical sensitivity check. '
        'Select from every earlier win in random order, random unusual wins, largest '
        'distance to the TT905 standard library, greedy coverage of unusual practice '
        'approaches, or the same coverage with equal mass on wins and faults. Each '
        'target launch has equal mass within its class. Use diminishing credit up to '
        'the TT988 radius. No held approaches, metadata, physical trajectories or motor '
        'qualities used in selection. These are equal retention and response budgets, '
        'not a reduction in camera exposures or recorded games.',
        test='After freezing all archives, evaluate the 53 TT969 and 77 TT994 prior '
        'unusual arrivals. All labels were known in earlier studies. Check distinct '
        'launch IDs and fingerprints. Report held faults with one and five in-radius '
        'past wins. In TT1105 test the same four nearest encoder drives for each of '
        'the first four random archives per sampling rule and each fixed archive at '
        '24. Use exact target +6 posture, no interpolation or follow-up camera update. '
        'Include nearest saves and spoiled wins and the hindsight union over four.',
        gate='Primary active at 24 must cover at least half of failures on each roster, '
        'at least 1.5 times the uniform mean pooled across both, and beat the mean '
        'random unusual coverage on both. For motor followup also require four more '
        'pooled recoverable misses than uniform mean and no more first-choice losses. '
        'No policy promotion or game credit.'))


def first_per_launch(order, episode, n):
    seen = set()
    chosen = []
    for row in order:
        if episode[row] not in seen:
            chosen.append(row)
            seen.add(episode[row])
            if len(chosen) == n:
                return np.array(chosen)
    raise ValueError('Too few launches with eligible public responses')


def mass(groups, mask):
    """A long rally cannot dominate merely by supplying more observations."""
    _, idx, size = np.unique(groups[mask], return_inverse=True, return_counts=True)
    result = np.zeros(len(groups))
    result[mask] = 1. / (len(size) * size[idx])
    return result


def cover(key, episode, rare, paid, radius, n, balance):
    """Maximize the nearest retained example's proximity for every earlier unusual cue."""
    choices = np.flatnonzero(paid)
    target = np.flatnonzero(rare)
    kernel = np.maximum(0., 1.-(cdist(key[choices], key[target])/radius)**2)
    group = episode[target]
    if balance:
        weights = (mass(group, paid[target]) + mass(group, ~paid[target])) / 2
    else:
        weights = mass(group, np.ones(len(group), bool))
    assert abs(weights.sum()-1.) < 1.e-10
    order = []
    available = np.ones(len(choices), bool)
    best = np.zeros(len(target))
    for _ in range(n):
        score = np.maximum(0., kernel-best) @ weights
        score[~available] = -1.
        i = score.argmax()
        assert score[i] > 0.
        order.append(choices[i])
        available[episode[choices] == episode[choices[i]]] = False
        best = np.maximum(best, kernel[i])
    return np.array(order)


def select(data, plan):
    # Only cues, awards, and sequential point boundaries enter this function.
    key, paid, dist, episode = [data[k] for k in ['key','paid','distance','episode']]
    radius = plan['radius']
    rare = dist > radius
    n = max(plan['budgets'])
    rng = np.random.default_rng(plan['seed'])
    result = {}
    for name, mask in zip(RANDOM, [paid, paid & rare], strict=True):
        eligible = np.flatnonzero(mask)
        result[name] = np.stack([first_per_launch(rng.permutation(eligible), episode, n)
                                 for _ in range(plan['repeats'])])
    wins = np.flatnonzero(paid)
    result['extreme'] = first_per_launch(wins[np.argsort(-dist[wins])], episode, n)[None]
    for name in ['cover', 'active']:
        result[name] = cover(key, episode, rare, paid, radius, n, name=='active')[None]
    return result


def run():
    p = A.load(PLAN)
    assert all(A.digest(f) == h for f, h in p['pins'].items())
    with np.load(A.PUBLIC) as f:
        d = dict(f)
    indices = select(d, p)
    summary = {}
    for name, rows in indices.items():
        assert np.all(d['paid'][rows])
        assert all(len(set(d['episode'][r])) == len(r) for r in rows)
        summary[name] = {b: dict(unusual=float(np.mean(np.sum(d['distance'][rows[:, :b]]>p['radius'], axis=1))),
                                 openings=float(np.mean(np.sum(d['leg'][rows[:, :b]]==0, axis=1))))
                         for b in p['budgets']}
    np.savez_compressed(SELECTED, **indices)
    A.write(SUMMARY, dict(protocol=A.digest(PLAN), indices=A.digest(SELECTED), stats=summary, cpu=process_time()))
    print(summary, flush=True)


if __name__ == '__main__':
    if not PLAN.exists():
        design()
    run()
