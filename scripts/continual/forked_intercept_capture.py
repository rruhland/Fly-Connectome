"""CL1912. Replay historical approach commands against the opposite physical return."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

import numpy as np

from . import interior_contact_exchange as exchange
from .interior_contact_exchange import native, clock, pins, read, cpu, digest, study

ROOT = Path('artifacts/cl1912_forked_intercept')
PLAN = ROOT/'PROTOCOL.md'
LOCK = '558c06f5ec2a25203925f31b713c613014944c7a89938e4e018c9f184ad28def'
OUT = ROOT/'alternate.npz'
REPORT = ROOT/'capture.json'


def inputs(files):
    assert digest(PLAN) == LOCK
    prior = read(exchange.OUT)
    assert all(digest(k) == h for k, h in prior['pins'].items())
    files.update({PLAN, Path(__file__), exchange.OUT, *map(Path, prior['pins'])})
    for case in native.inputs(files):
        pair = [r for r in prior['rows'] if (r['i'], r['j']) == case[:2]]
        if pair:
            assert [v['alternate'] for v in pair] == [False, True]
            yield case, pair


def alternate(original, j):
    def draw(card, leg, *args, **kwargs):
        q = original(card, leg, *args, **kwargs)
        if leg == j:
            q = list(q)
            q[0] = float(-np.sign(q[0])*.25)
        return q
    return draw


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt1432_long_cut as long
    from . import intercept_games as motor
    assert not OUT.exists() and not REPORT.exists()
    files = set()
    ready = read(native.source.smooth.GAME)['ready']
    stock = motor.game.game.cap.opening
    states = []
    timing = read(clock.OUT)
    with (motor.context(), stock.live.base.stand.arena_context(), w.G.S.C.speed.fast_court(),
          w.W.court(ready) as (a, _), patch.object(w.N, 'S', far),
          w.N.course(a), w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        hand = long.P.T.motor('prior')
        for case, pair in inputs(files):
            i, j, start, at, early, s, p, _ = case
            a.launch(p['shot'], card=p['card'])
            a.partner.reset(seed=p['card']['seed'])
            rates = next(r['latest_tape'] for r in timing['rows'] if r['i'] == i)
            expected = [e for e in pair[1]['events'] if e.get('side') == -1
                        and e['kind'] in ('contact', 'legal_return')]
            assert len(expected) == 2
            with patch.object(far.Q.S, 'draw', alternate(far.Q.S.draw, j)), w.W.contact_observer(a, []):
                for k in range(expected[-1]['step']):
                    q = a.joints.copy()
                    if k >= start:
                        np.testing.assert_array_equal(q[:5], pair[1]['seen'][k-start][2])
                    else:
                        np.testing.assert_array_equal(q[:5], p['obs'][k][2])
                    if k == at:
                        ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                        args = (np.zeros_like(hand.actor.gain), q, prev, ref, hand.limits[0])
                        cut = long.P.cache._Cut.capture(a, args)
                        assert not cut.received and not long.P.V.table_contact(a.events, k)
                        states.append(dict(i=i, j=j, at=at, state=cut.state, q=q, prev=prev, ref=ref))
                    prev = q
                    _, _, done, cap, _ = a.exchange(np.array(p['actions'][k]) if k < start else np.r_[rates[k-start], 0.],
                                                       w.W.motor.MP.FAR_COMMAND)
                    assert not cap and not done
            actual = [e for e in a.events if e.get('side') == -1 and e['kind'] in ('contact', 'legal_return')][-2:]
            assert w.digest_json(actual) == w.digest_json(expected), (actual, expected)
            print(i, j, at, cpu(), flush=True)
    assert len(states) == 3
    np.savez_compressed(OUT, **{k: np.stack([r[k] for r in states]) for k in states[0]})
    files.add(OUT)
    with REPORT.open('x') as f:
        json.dump(dict(cpu=cpu(), pins=pins(files)), f)
        f.write('\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
