"""CL911. Reconstruct an updating learner from an empty state at each new game."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import intercept_games as live, grip_play_replay as verify
from .intercept_games import train, game, DECK, digest, base
from .fresh_revision import _read, _write

ROOT = Path('artifacts/cl911_intercept_reset')


def build(files):
    bank, excluded, _ = train.training(files)
    earlier = base.fit.load(files)
    deck = train.load(DECK, files)['deck']
    assert excluded.isdisjoint(map(int, deck['fingerprints']))

    def new(i):
        # No optical updates from any other start.
        agent = live.Rally('carry', earlier, bank)
        agent.player.memory.read = lambda key: np.zeros((46, 5))
        agent.begin((-1, 1)[i % 2])
        return agent

    return deck, new


def issue(agent, g, deck, i, ready, feed):
    stride, lo, hi = agent.player.bank.limits[:, :5]
    for k, p in enumerate(g['points']):
        assert feed.required_serve(deck, i, k) == (p['card'], p['shot'])
        agent.point()
        ref = np.asarray(ready[:5])
        paid = {e['step'] for e in p['events'] if e['kind'] == 'legal_return' and e['side'] == 1}
        for j, ((receipt, x, q, r), u) in enumerate(zip(p['obs'], p['actions'], strict=True)):
            assert receipt == (j in paid)
            np.testing.assert_array_equal(ref, r)
            cmd = agent.step(receipt, x, np.array(q), ref)
            if not np.array_equal(u, np.r_[cmd, 0.]):
                return [k, j]
            ref = np.clip(ref+stride*cmd, lo, hi)
    return None


def write(name, rows, files, start):
    _write(ROOT/name, dict(rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


def screen():
    from scripts.experimental import tt462_streak_witness as feed
    from scripts.experimental import tt1188_switch_witness as w
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    files = {Path(__file__), Path(feed.__file__), Path(live.__file__), ROOT/'PROTOCOL.md', plan}
    ready = _read(plan)['ready']
    deck, new = build(files)
    groups = {}
    for k in ('carry', 'initial', 'unit'):
        d = train.load(live.ROOT/k/f'live-{live.ROLES.index(k)}.json.gz', files)
        assert d['feeds_sha256'] == digest(feed.motor.G.FEEDS)
        groups[k] = d['games']
    rows = []
    for i in range(24):
        diffs = {}
        row = dict(i=i, match=None, diff=diffs)
        for k, gs in groups.items():
            agent = new(i)
            diffs[k] = issue(agent, gs[i], deck, i, ready, feed)
            if diffs[k] is None:
                row.update(match=k, requests=agent.requests, history=agent.player.memory.n)
                break
        rows.append(row)
    write('screen.json.gz', rows, files, start)
    print([r['match'] for r in rows], flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    screen()
