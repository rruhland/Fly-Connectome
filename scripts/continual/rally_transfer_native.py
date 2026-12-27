"""CL1687. Native branch replay with fixed public forecasts and independent tape checks."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import award_pan_capture as capture, late_meeting_drive as drive, rally_transfer as fit
from .award_pan_capture import cpu, digest, pins, pan
from .late_meeting_native import HEIGHTS, cuts
from .rally_transfer import ROOT, ROLES

PRACTICE = ROOT.parent/'cl909_intercept_games/carry/live-3.json.gz'
BASE = pan.ROOT/'trials.json.gz'
STATES = pan.ROOT/'cuts.npz'
OUT = ROOT/'trials.json.gz'
HASHES = {PRACTICE:'6f9a2f1e228a675489a8a7e4cef39c375df269099e0f7f0106107d296ff064e9',
          BASE:'9318d41c283c2e6807f4fc7dd312a3a93018791245b574357dffc39d60679487',
          STATES:'2f46a262043f835fa716941581afbf5bfd37a93ef7aa28c51a74b6ea88fb7f34',
          ROOT/'PROTOCOL.md':fit.LOCK}


def read(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def batch(old, offset, budgets, limits, arm, shift):
    ref = np.array(old['ref']) + [offset, 0., 0., 0., 0.]
    rates = [pan.endings(old, ref, limits)]
    prior = np.array(old['prior_code'])
    prior[0] -= offset
    info = []
    for role in ROLES:
        u, details = fit.refit(np.array(old['f']), ref, prior, budgets[role],
                               limits, arm, shift)
        rates.append(u)
        info.extend(details)
    return np.concatenate(rates), info


def grade(job, env, t, cut, actions, base):
    np.testing.assert_array_equal(actions[:2], base['rates'])
    tests = []
    for dz, old in zip(HEIGHTS, base['tests'], strict=True):
        assert dz == old['height']
        state = t.A.shifted(env[2], cut, dz) if dz else cut
        result, q, steps = drive.proof(job, env, state, actions)
        hit = (result['approach'][:, 18] == 1).tolist()
        legal = result['legal'].astype(bool).tolist()
        assert hit[:2] == old['hit'] and legal[:2] == old['legal']
        tests.append(dict(height=dz, hit=hit, legal=legal, steps=steps,
                          exit=[drive.finite(x) for x in result['exit']]))
        if not dz:
            measured = [a[:n].tolist() for a,n in zip(q, steps, strict=True)]
            assert measured[:2] == base['q']
    return dict(tests=tests, q=measured, rates=actions.tolist())


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    assert all(digest(p) == v for p, v in HASHES.items())
    records, source = capture.archives()
    earlier = read(BASE)
    assert all(digest(k) == v for k, v in earlier['pins'].items())
    games = read(PRACTICE)['games']
    seen = {g['points'][0]['card']['id'] for g in games}
    assert seen.isdisjoint({r['id'] for r in source['rows']})
    limits = np.array(source['limits'])
    budgets, count = fit.learn(games, limits)
    print(count, budgets, flush=True)
    with np.load(STATES) as stream:
        data = dict(stream)

    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import braking_credit as job
    files = {*HASHES, *map(Path, earlier['pins']), Path(__file__), Path(fit.__file__),
             Path(body.__file__), body.MODEL, job.engine.forecast.optics.gap.DATA}
    arm, shift = body.Arm(), job.engine.load_shift()
    rows = []
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    env = long, sim, arena
    try:
        np.testing.assert_array_equal(limits, hand.limits[:, :5])
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for i, base in enumerate(earlier['rows']):
                if cpu() >= 154:
                    break
                j, p = divmod(i, len(pan.OFFSETS))
                old = source['rows'][j]
                assert old['id'] == base['id'] == data['id'][i]
                assert old['offset'] == base['shift'] == data['shift'][i]
                assert old['tick'] == base['cue'] == data['tick'][i]
                assert records[j]['requests'][1]['choice']['f'] == old['f']
                offset = pan.OFFSETS[p]
                assert base['offset'] == offset == data['offset'][i]
                rates, fits = batch(old, offset, budgets, limits, arm, shift)
                report = grade(job,env,t,cuts(hand,long,data,i),rates,base)
                rows.append(dict(id=old['id'], offset=offset, shift=old['offset'],
                                 fits=fits, **report))
                print(len(rows), old['id'], offset, round(cpu(),2), flush=True)
    finally:
        arena.close()
        stock.close()
    payload = dict(rows=rows, budgets={k:v.tolist() for k,v in budgets.items()},
                   count=count, pins=pins(files), cpu=cpu())
    with OUT.open('xb') as stream:
        raw = json.dumps(payload, separators=(',', ':'), allow_nan=False).encode()
        stream.write(gzip.compress(raw, compresslevel=4, mtime=0))
    print(len(rows), cpu(), flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
