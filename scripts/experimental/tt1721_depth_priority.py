"""Direct the extra verified shortlist toward a distinct bounce depth."""

from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt1720_fast_left as pressure
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1721_depth_priority')
CASES = ((7204, 1), (12319, 2), (10825, 2), (2871, 3))
OFFSETS = ((0., 0.), (-.025, .15), (-.045, .28), (-.065, .48))
COARSE_DT = .018
COARSE_DEPTH_CHANGE = .20


def bounce_depth(position, velocity, spin, plant):
    xyz, drive, rotation = (x.copy() for x in (position, velocity, spin))
    depth = np.full(len(xyz), np.nan)
    for _ in range(60):
        a = -plant.DRAG * np.linalg.norm(drive, axis=1, keepdims=True) * drive
        a += plant.LIFT * np.cross(rotation, drive)
        a[:, 2] -= 9.81
        following = xyz + COARSE_DT * (drive + .5 * COARSE_DT * a)
        hits = (xyz[:, 2] >= plant.TABLE_TOP) & (following[:, 2] < plant.TABLE_TOP)
        blend = (xyz[hits, 2] - plant.TABLE_TOP) / (xyz[hits, 2] - following[hits, 2])
        depth[hits] = -(xyz[hits, 1] + blend * (following[hits, 1] - xyz[hits, 1]))
        xyz = following
        drive += COARSE_DT * a
        rotation *= 1. - .18 * COARSE_DT
    return depth


def prioritized(staged, ordinary, leg, trials):
    spin = pressure.pilot.spin
    original_rank = spin.B.search.rank

    def choose(p, target, position, velocity, now, short_ball):
        args = p, target, position, velocity, now, short_ball
        ranked = spin.B.search.rank
        if ranked is original_rank:
            return ordinary(*args)
        previous_bounce = pressure.previous(p, leg)[0]['depth']

        def rank(xyz, drive, rotation, goal):
            costs = ranked(xyz, drive, rotation, goal)
            ok = np.flatnonzero(np.isfinite(costs))
            depth = bounce_depth(xyz[ok], drive[ok], rotation[ok], spin.plant)
            remains = ((depth >= .12) & (depth <= p.arena.table_half_length)
                       & (abs(depth - previous_bounce) >= COARSE_DEPTH_CHANGE))
            costs[ok[~remains]] = np.inf
            return costs

        with patch.object(spin.B.search, 'rank', rank):
            return ordinary(*args)

    return staged(choose, leg, trials)


def run():
    prior = pressure.ROOT / 'summary.json'
    pairs = pressure.ROOT / 'paired.json.gz'
    if _hash(pairs) != _read(prior)['pairs']:
        raise ValueError('Changed TT1720 comparison')
    if any(r['selected'] for r in _read(pairs) if (r['case']['launch'], r['case']['leg']) in CASES):
        raise ValueError('Expected only previously unchanged prefixes')
    base = pressure.staged
    with patch.multiple(pressure, ROOT=ROOT, CASES=CASES, OFFSETS=OFFSETS,
                        staged=lambda ordinary, leg, trials: prioritized(base, ordinary, leg, trials)):
        pressure.run()
    files = (Path(__file__), prior, pairs, ROOT / 'summary.json', ROOT / 'protocol.json')
    pins = {str(p.resolve().relative_to(Path.cwd())): _hash(p) for p in files}
    _write(ROOT / 'depth-protocol.json', dict(pins=pins, coarse_step_s=COARSE_DT, coarse_depth_change_m=COARSE_DEPTH_CHANGE,
        method='Keep the ordinary default search exactly. In the four added brush searches only, '
        'limit the coarse shortlist to an estimated first bounce at least 20 cm away in depth '
        'from the preceding bounce. Reuse TT1720 actual native qualification and fallback.'))


if __name__ == '__main__':
    run()
