"""CL1732. Restore first inward practice states for paired native evaluation."""
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path('artifacts/cl1732_moving_pairs')
PRACTICE = Path('artifacts/cl1731_paired_endings/practice.json.gz')
GAMES = Path('artifacts/cl909_intercept_games/carry/live-3.json.gz')


def schedule(games, rows, vision):
    orders = []
    for game, g in enumerate(games):
        p, = g['points']
        obs = p['obs']
        save = {}
        for row in rows:
            if row['game'] != game or row['gap'] <= .055:
                continue
            j = row['leg']
            prev, r = g['requests'][j-1:j+1]
            cue = r['tick']
            credit = next(k for k in range(prev['tick']+1, cue+1) if obs[k][0])
            at, key = vision.read(((obs[k][1], k == cue) for k in range(credit, cue+1)), 0)
            tick = credit+at
            assert key is not None and tick < cue and tick not in save
            assert not np.any(np.asarray(p['actions'][tick:cue])[:, :5])
            save[tick] = j
        if save:
            orders.append((max(save)/len(save), game, save))
    return sorted(orders)


def main():
    from . import offer_capture as old, early_motion as vision
    from .late_meeting_capture import cpu, digest, pins
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as rival
    from scripts.experimental import tt1432_long_cut as long
    from scripts.experimental.tt4_transfer_trial import _read

    output = ROOT/'cuts.npz'
    assert not output.exists()
    assert digest(ROOT/'PROTOCOL.md') == '344a1bafb413e26b04e4a779e607640d46ade0ef20984ab3aff1fba02ddc05e3'
    assert digest(PRACTICE) == '84aae838432e7d7a7fbe72555f54e366a1d2b7a7ffc4ffc8a3db79dcb853ee41'
    assert digest(GAMES) == '6f9a2f1e228a675489a8a7e4cef39c375df269099e0f7f0106107d296ff064e9'
    games = _read(GAMES)['games']
    with gzip.open(PRACTICE) as stream:
        order = schedule(games, json.load(stream)['rows'], vision)
    assert sum(len(save) for _, _, save in order) == 42
    stock = old.game.cap.opening
    stand = stock.live.base.stand
    plan = w.G.S.C.NEAR.source.PLAN
    files = {Path(__file__), plan, GAMES, PRACTICE, ROOT/'PROTOCOL.md'}
    files.update(Path(m.__file__) for m in (w, w.W, w.N, rival, w.G.S.C.speed,
                                          stand, stock, vision, long, long.P.cache, long.P.V))
    cuts = []
    with (stand.arena_context(), w.G.S.C.speed.fast_court(), w.W.court(_read(plan)['ready']) as (a, _),
          patch.object(w.N, 'S', rival), w.N.course(a), w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        motor = long.P.T.motor('prior')
        for _, game, save in order:
            p, = games[game]['points']
            a.launch(p['shot'], card=p['card'])
            a.partner.reset(seed=p['card']['seed'])
            batch = []
            for tick, u in enumerate(np.asarray(p['actions'])):
                if tick % 50 == 0 and cpu() >= 92:
                    break
                if tick in save:
                    j = save[tick]
                    _, _, q, reference = p['obs'][tick]
                    ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                    np.testing.assert_array_equal(a.joints[:5], q)
                    np.testing.assert_allclose(ref[:5], reference, atol=1e-10, rtol=0)
                    events = [e for e in p['events'] if e['step'] <= tick]
                    assert w.digest_json(a.events) == w.digest_json(events)
                    params = (np.zeros_like(motor.actor.gain), a.joints.copy(), last, ref, motor.limits[0])
                    c = long.P.cache._Cut.capture(a, params)
                    assert not c.received and not long.P.V.table_contact(p['events'], tick)
                    batch.append(dict(index=[game, j, tick], state=c.state, q=a.joints.copy(),
                                      prev=last, ref=ref))
                    if tick == max(save):
                        break
                last = a.joints.copy()
                _, _, done, limit, _ = a.exchange(u, w.W.motor.MP.FAR_COMMAND)
                assert not (done or limit)
            if len(batch) < len(save):
                break
            cuts.extend(batch)
            print(game, len(cuts), round(cpu(), 2), flush=True)
    with output.open('xb') as f:
        np.savez_compressed(f, **{k: np.stack([r[k] for r in cuts]) for k in cuts[0]})
    with (ROOT/'capture.json').open('x') as f:
        json.dump(dict(order=order, cpu=cpu(), pins=pins(files | {output})), f, indent=2)
        f.write('\n')
    print(len(cuts), cpu(), flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
