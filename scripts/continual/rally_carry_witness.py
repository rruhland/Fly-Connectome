"""CL1852. Independent native replay and physical state capture strictly for grading."""
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import rally_carry_score as score
from .rally_carry_score import ROOT, RESULT, LOCK, OUT, ROLES, read, pins, digest, cpu

REPORT = ROOT/'witness.json'
CUTS = ROOT/'states.npz'
PLAN = ROOT/'RESOLUTION.md'
REACH = ROOT/'REACH.md'


def cues(r, game):
    offset, j = 0, 0
    for index, p in enumerate(game['points']):
        for leg in range(p['offers']):
            req = r['requests'][j]
            z = req['revision']
            if (leg > 0 or z['length'] <= 4) and z['weight'] and any(z['delta']):
                yield index, req['tick']-offset, j, leg
            j += 1
        offset += len(p['obs'])
    assert j == len(r['requests'])


def order(summary, rows, games):
    priority = [r['key'] for r in rows if r['role'] == 'carry']
    effects = Counter()
    for group in summary['combined']['vs'].values():
        for r in group['rows']:
            if r['change'] and r['change']['direct']:
                effects.update(r['keys'])
    rest = sorted((k for k in games if k not in priority), key=lambda k: -games[k]['returns'])
    if rest:
        priority.append(rest.pop(0))
    return priority+sorted(rest, key=lambda k: -effects[k])


def run(limit):
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt1432_long_cut as long
    from . import intercept_games as study, grip_play_replay as verifier

    assert not REPORT.exists() and not CUTS.exists()
    summary = json.loads(RESULT.read_bytes())
    assert all(digest(k) == v for k, v in summary['pins'].items())
    files = {Path(__file__), RESULT, PLAN, REACH, *map(Path, summary['pins'])}
    files.update(Path(m.__file__) for m in (verifier, long, long.P.cache, long.P.V, w.G.S.C.speed))
    data = read(OUT)
    ready = json.loads(LOCK.read_bytes())['ready']
    games = {k: read(ROOT/f'{k}.json.gz') for k in data['branches']}
    rows = data['rows'][:summary['n']*len(ROLES)]
    roster = order(summary, rows, games)
    by_key = {r['key']: r for r in rows if r['role'] == 'carry'}
    wanted = {}
    for key, r in by_key.items():
        offsets = np.cumsum([0]+[len(p['obs']) for p in games[key]['points']])
        wanted[key] = {int(offsets[index])+tick: (index, tick, j, leg)
                       for index, tick, j, leg in cues(r, games[key])}
    proof = dict(order=roster, eligible={k: len(v) for k, v in wanted.items()},
                 games={}, metadata=[], limit=limit)
    stock = study.game.game.cap.opening
    cuts = []

    with (stock.live.base.stand.arena_context(), w.G.S.C.speed.fast_court(), w.W.court(ready) as (a, _),
          patch.object(w.N, 'S', far), w.N.course(a), w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        body = long.P.T.motor('prior')
        step = a.exchange
        pos, prev = 0, None

        def collect(*args, **kwargs):
            nonlocal pos, prev
            q = a.joints.copy()
            if pos in wanted.get(key, {}):
                index, tick, j, leg = wanted[key][pos]
                p = g['points'][index]
                assert tick > 0 and prev is not None
                ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                np.testing.assert_allclose(p['obs'][tick][3], ref[:5], atol=1.e-10, rtol=0)
                params = np.zeros_like(body.actor.gain), q, prev, ref, body.limits[0]
                cut = long.P.cache._Cut.capture(a, params)
                assert not cut.received and not long.P.V.table_contact(p['events'], tick)
                cuts.append(dict(q=q, prev=prev, ref=ref, state=cut.state))
                proof['metadata'].append(dict(key=key, index=index, at=tick, j=j, leg=leg))
            pos, prev = pos+1, q
            return step(*args, **kwargs)

        with patch.object(a, 'exchange', collect):
            for key in roster:
                if cpu() >= limit:
                    break
                pos, prev, g = 0, None, games[key]
                parts = verifier.repeat(w, a, g)
                assert pos == sum(len(p['obs']) for p in g['points'])
                proof['games'][key] = [{k: r[k] for k in ('steps', 'contacts', 'count', 'placements', 'events')}
                                       for r in parts]
                print(key, g['returns'], len(cuts), round(cpu(), 2), flush=True)
    assert len(cuts) == sum(len(wanted.get(k, {})) for k in proof['games'])
    np.savez_compressed(CUTS, **{k: np.stack([v[k] for v in cuts]) for k in cuts[0]} if cuts else {})
    files.add(CUTS)
    proof.update(cpu=cpu(), pins=pins(files))
    with REPORT.open('x') as f:
        json.dump(proof, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run(float(sys.argv[1]))
