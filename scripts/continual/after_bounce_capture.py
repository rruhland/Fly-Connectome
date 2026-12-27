"""CL1837. Record incoming native states and verify the archived CL1829 player."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

import numpy as np

from . import reply_effect_games as active
from .reply_effect_games import study, read, cpu, pins, digest, smooth, reference, replay

ROOT = Path('artifacts/cl1837_after_bounce')
PLAN = ROOT / 'PROTOCOL.md'
SOURCE = smooth.ROOT / 'results.json'
CUTS = ROOT / 'cuts.npz'
REPORT = ROOT / 'cuts.json'


def games(files):
    data = read(smooth.GAME)
    base = read(study.OUT)
    locked = json.loads(SOURCE.read_bytes())['pins']
    assert all(digest(k) == v for k, v in locked.items())
    files.update((PLAN, SOURCE, smooth.GAME, study.OUT, Path(__file__), *map(Path, locked)))
    for i, row in enumerate(data['rows']):
        src = row['source']
        if src == 'raw':
            src = base['rows'][3*i+2]['source']
        if src in ('fixed', 'original'):
            path = reference.path(src, i)
            game = read(path)['game']
        else:
            path = (smooth.ROOT if src.startswith('smooth-') else study.ROOT) / f'{src}.json.gz'
            game = read(path)
        files.add(path)
        assert len(row['requests']) == game['returns']+1 and row['i'] == i
        assert all(p['offers'] == 0 for p in game['points'][:-1])
        yield i, row, dict(game, requests=row['requests'], history=row['after']['lessons'])


def offers(game):
    p = game['points'][-1]
    offset = sum(len(o['actions']) for o in game['points'][:-1])
    assert len(game['requests']) == p['offers']
    for j, req in enumerate(game['requests'][1:], 1):
        yield j, req['tick']-offset, req, p['placements']['delivered'][j]


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt1432_long_cut as long
    from . import intercept_games as motor

    assert not CUTS.exists() and not REPORT.exists()
    files = {Path(m.__file__) for m in (active, w, w.W, far, long, long.P.cache, long.P.V, w.G.S.C.speed)}
    ready = read(smooth.GAME)['ready']
    stock = motor.game.game.cap.opening
    states, commands = [], []
    _, old, _ = reference.roster()
    with (motor.context(), stock.live.base.stand.arena_context(), w.G.S.C.speed.fast_court(),
          w.W.court(ready) as (a, _), patch.object(w.N, 'S', far),
          w.N.course(a), w.G.S.C.NEAR.local.partner.enabled([]),
          patch.object(study.policy, 'resume', smooth.resume)):
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        body = long.P.T.motor('prior')
        actor = study.player('raw', old)
        direct = actor.player.command
        proposals = {}

        def record(*args):
            rate = direct(*args)
            p = actor.player
            if p.leg > 1 and len(p.track) == 5:
                proposals[p.leg-1] = p.commands.copy()
            return rate

        actor.player.command = record
        for i, row, g in games(files):
            proposals.clear()
            assert row['before'] == study.snapshot(actor)
            actor.begin((-1, 1)[i % 2])
            assert replay.reissue(actor, g, ready) is None
            assert actor.requests == g['requests'] and row['after'] == study.snapshot(actor)
            p = g['points'][-1]
            cues = {at: j for j, at, req, delivered in offers(g)}
            assert set(proposals) == set(cues.values())
            a.launch(p['shot'], card=p['card'])
            a.partner.reset(seed=p['card']['seed'])
            with w.W.contact_observer(a, []):
                for k, u in enumerate(np.array(p['actions'])):
                    q = a.joints.copy()
                    np.testing.assert_array_equal(q[:5], p['obs'][k][2])
                    if k in cues:
                        ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                        np.testing.assert_allclose(ref[:5], p['obs'][k][3], atol=1e-10, rtol=0)
                        args = (np.zeros_like(body.actor.gain), q, prev, ref, body.limits[0])
                        cut = long.P.cache._Cut.capture(a, args)
                        assert not cut.received and not long.P.V.table_contact(p['events'], k)
                        states.append(dict(i=i, j=cues[k], at=k, state=cut.state, q=q,
                                           prev=prev, ref=ref, proposal=proposals[cues[k]]))
                    prev = q
                    _, _, end, cap, _ = a.exchange(u, w.W.motor.MP.FAR_COMMAND)
                    assert not cap and bool(end) == (k+1 == len(p['actions']))
            assert w.digest_json(a.events) == w.digest_json(p['events'])
            commands.append([sum(len(o['actions']) for o in g['points']), len(p['actions'])])
            print(i, len(states), round(cpu(), 2), flush=True)
    assert len(states) == 180
    np.savez_compressed(CUTS, **{k: np.stack([row[k] for row in states]) for k in states[0]})
    files.add(CUTS)
    with REPORT.open('x') as f:
        json.dump(dict(commands=commands, pins=pins(files), cpu=cpu()), f)
        f.write('\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
