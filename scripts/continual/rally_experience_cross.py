"""CL1888. Cross the two bias sizes and signs on each original held panel."""
import gzip
import json
import os
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import rally_experience as p, rally_experience_native as native
from .rally_reuse_screen import digest, pins, read

PLAN = p.ROOT/'CROSS.md'
LOCK = '96e7de871665ab7571e5ac7dffac8b8e7fd709d707e5936ad7c11f8e9a7623c1'
FIRST = '21d6dab5aa97a8f76b74981e21097406c70dbd40b93dda04cc8106c11d21e21f'
TRIALS = p.ROOT/'cross.json.gz'
REPORT = p.ROOT/'cross.json'
LEVELS = (-60, -40, 40, 60)


def shift(level, game):
    return (level/1000.)*(-1 if 8 <= game < 16 else 1)


def actions(old, bank, arm, origin, limits):
    f, ref = np.asarray(old['cue']), np.asarray(old['ref'])
    tapes, ds = [], []
    for level in LEVELS:
        obs = p.translate(f, shift(level, old['game']))
        for k in range(3):
            u, code = p.issue(bank, obs, ref, limits, k)
            ds.append(p.radii(arm, origin, ref, obs, code).tolist())
            tapes.append(u)
    return np.stack(tapes), ds


def run():
    from . import braking_credit as job, late_meeting_drive as replay
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body

    assert digest(PLAN) == LOCK and digest(p.TRIALS) == FIRST
    assert not TRIALS.exists() and not REPORT.exists()
    assert os.sched_getaffinity(0) == {2} and os.environ['OMP_THREAD_LIMIT'] == '1'
    base = read(p.TRIALS)
    assert all(digest(k) == v for k, v in base['pins'].items())
    files = {Path(__file__), PLAN, p.TRIALS, *map(Path, base['pins'])}
    cases, bank, origin, _ = native.roster(files)
    arm = body.Arm()
    arena, hand, sim, stock, guard = job.engine.access.setup(t, 2, np.zeros(3))
    limits = hand.limits[:, :5]
    np.testing.assert_array_equal(limits, base['limits'])
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for case, old in zip(cases[159:], base['rows'][159:], strict=True):
                if process_time() > 165.:
                    break
                panel, game, (s, point, at, leg, req, _) = case
                assert (panel, game, leg, at) == tuple(old[k] for k in ('panel', 'game', 'leg', 'at'))
                assert req['choice']['f'] == old['cue']
                batch, distances = actions(old, bank, arm, origin, limits)
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                padded = np.pad(batch, ((0, 0), (0, replay.model.HORIZON-46), (0, 0)))
                out, q, steps = replay.proof(job, (long, sim, arena), cut, padded)
                awards, hits = out['legal'].astype(bool), out['approach'][:, 18] == 1
                for j, level in enumerate(LEVELS):
                    if shift(level, game) == old['bias']:
                        idx = slice(3*j, 3*j+3)
                        np.testing.assert_array_equal(batch[idx], old['tapes'][:3])
                        np.testing.assert_array_equal(awards[idx], old['wins'][0][:3])
                        np.testing.assert_array_equal(hits[idx], old['hits'][0][:3])
                        assert distances[idx] == old['distances'][:3]
                        assert [a[:b].tolist() for a, b in zip(q[idx], steps[idx])] == old['q'][:3]
                        break
                else:
                    raise AssertionError('missing original condition')
                rows.append(dict(panel=panel, game=game, leg=leg, distances=distances,
                                 wins=awards.tolist(), hits=hits.tolist()))
                if len(rows) == 1 or len(rows) % 30 == 0:
                    print(len(rows), process_time(), flush=True)
    finally:
        arena.close()
        stock.close()
    data = dict(rows=rows, checks=12*len(rows), pins=pins(files), cpu=process_time())
    with TRIALS.open('xb') as f:
        f.write(gzip.compress(json.dumps(data, allow_nan=False, separators=(',', ':')).encode(),
                              mtime=0))
    print('complete', len(rows), process_time())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
