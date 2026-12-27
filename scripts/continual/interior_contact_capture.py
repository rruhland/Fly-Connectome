"""CL1905. Match two cuts for every follow-up on the shared CL1790 histories."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

import numpy as np

from . import after_bounce_capture as source, drive_stagger_native as previous
from .after_bounce_capture import read, digest, pins, cpu, study

ROOT = Path('artifacts/cl1905_interior_contact')
PLAN = ROOT/'PROTOCOL.md'
LOCK = '06f421fe343b7a86408a7d9a0af6bee0536a9747f5ff664346315d6f028e0ce8'
CUTS = ROOT/'early.npz'
REPORT = ROOT/'early.json'


def examples(files):
    archived = read(previous.OUT)
    assert all(digest(k) == h for k, h in archived['pins'].items())
    files.update(map(Path, archived['pins']))
    files.update((previous.OUT, source.CUTS, source.REPORT))
    with np.load(source.CUTS) as data:
        states = {(int(r[0]), int(r[1])): dict(zip(data.files, r)) for r in zip(*map(data.get, data.files))}
    for row in archived['rows']:
        i = row['i']
        g = read(f'artifacts/cl1790_fresh_effort/fixed-{i}.json.gz')['game']
        p = g['points'][-1]
        off = sum(len(pt['actions']) for pt in g['points'][:-1])
        cuts = {}
        for j, at, req, grade in source.offers(g):
            t = g['requests'][j-1]['recovery']+4-off
            assert p['placements']['delivered'][j-1]['near_contact']['time'] < t/60 < at/60
            assert states[i, j]['at'] == at
            cuts[t] = (j, at, states[i, j], grade)
        yield i, p, cuts


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt1432_long_cut as long
    from . import intercept_games as motor
    assert not CUTS.exists() and not REPORT.exists() and digest(PLAN) == LOCK
    files = {PLAN, Path(__file__), Path(source.__file__), Path(previous.__file__)}
    ready = read(source.smooth.GAME)['ready']
    stock = motor.game.game.cap.opening
    states = []
    with (motor.context(), stock.live.base.stand.arena_context(), w.G.S.C.speed.fast_court(),
          w.W.court(ready) as (a, _), patch.object(w.N, 'S', far),
          w.N.course(a), w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        hand = long.P.T.motor('prior')
        for i, p, cuts in examples(files):
            cues = {u[1]: u[2] for u in cuts.values()}
            a.launch(p['shot'], card=p['card'])
            a.partner.reset(seed=p['card']['seed'])
            with w.W.contact_observer(a, []):
                for k, u in enumerate(np.array(p['actions'])):
                    q = a.joints.copy()
                    np.testing.assert_array_equal(q[:5], p['obs'][k][2])
                    if k in cuts or k in cues:
                        ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                        args = (np.zeros_like(hand.actor.gain), q, prev, ref, hand.limits[0])
                        cut = long.P.cache._Cut.capture(a, args)
                        if k in cues:
                            np.testing.assert_array_equal(cut.state, cues[k]['state'])
                        else:
                            j, at, _, _ = cuts[k]
                            states.append(dict(i=i, j=j, at=at, start=k, state=cut.state, q=q,
                                               prev=prev, ref=ref, received=cut.received, latch=False))
                    prev = q
                    _, _, end, cap, _ = a.exchange(u, w.W.motor.MP.FAR_COMMAND)
                    assert not cap and bool(end) == (k+1 == len(p['actions']))
            assert w.digest_json(a.events) == w.digest_json(p['events'])
            print(i, len(states), cpu(), flush=True)
    assert len(states) == 31
    np.savez_compressed(CUTS, **{k: np.stack([r[k] for r in states]) for k in states[0]})
    files.add(CUTS)
    with REPORT.open('x') as f:
        json.dump(dict(n=len(states), pins=pins(files), cpu=cpu()), f)
        f.write('\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
