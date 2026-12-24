"""CL916. Intervene at recovery with joint speeds measured during earlier play."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import intercept_reset as study
from . import stroke_replication as source
from .intercept_reset import train, game, verify, _read, _write, digest

ROOT = Path('artifacts/cl916_smooth_recovery')


def intervals(g):
    obs = [o for p in g['points'] for o in p['obs']]
    boundaries = np.cumsum([len(p['obs']) for p in g['points']])
    q = np.array([o[2][:5] for o in obs])
    for i, r in enumerate(g['requests']):
        if 'recovery' not in r:
            continue
        lo = r['recovery']
        end = int(boundaries[boundaries > lo][0])
        start = int(max((x for x in boundaries if x <= lo), default=0))
        nxt = g['requests'][i+1]['tick'] if i+1 < len(g['requests']) else end
        yield q[start:end], lo-start, min(nxt, end-1)-start, nxt < end, obs[start][3][:5]


def speeds(games):
    segments = [q[lo:hi+1] for g in games for q, lo, hi, _, _ in intervals(g) if hi-lo >= 5]
    cap = np.percentile(np.concatenate([abs(q[5:]-q[:-5])/5 for q in segments]), 95, axis=0)
    assert np.all(cap > 0.)
    return cap


def trajectory(delta, cap, stride):
    rate = np.minimum(cap, .8*stride)
    n = max(1, int(np.ceil(max(abs(delta)/rate))))
    d = np.arange(n+1)[:, None]*rate
    v = np.diff(np.clip(delta, -d, d), axis=0)
    u = np.stack([np.convolve(axis, np.ones(4)/4) for axis in v.T], axis=1)
    return np.clip(u/stride, -.8, .8)


class Smoothed(source.Player):
    def step(self, receipt, x, q, ref):
        cmd = super().step(receipt, x, q, ref)
        if not self.recovering:
            return cmd
        j = self.phase-1-self.requests[-1]['recovery']
        if j == 0:
            self.retract = trajectory(self.initial-ref[:5], self.cap, self.player.bank.limits[0, :5])
        return self.retract[j] if j < len(self.retract) else np.zeros(5)


def build(files):
    bank, excluded, _ = train.training(files)
    earlier = source.base.fit.load(files)
    deck = train.load(source.DECK, files)['deck']
    assert excluded.isdisjoint(map(int, deck['fingerprints']))
    orig = train.load(source.ROOT/'carry/live-0.json.gz', files)['games']
    cap = speeds(train.load(source.PRACTICE, files)['games'])

    def new(i):
        gain, n = source.fit(orig[:i])
        agent = Smoothed('continue', earlier, bank, gain, n)
        agent.cap = cap
        agent.player.memory.read = lambda key: np.zeros((46, 5))
        agent.begin((-1, 1)[i % 2])
        return agent

    return deck, new


def write(name, rows, files, start):
    _write(ROOT/name, dict(rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    replay = slot >= 4
    slot %= 4
    start = process_time()
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    plan = env.S.C.NEAR.source.PLAN
    files = {Path(__file__), plan}
    files.update(Path(m.__file__) for m in (study, game, verify, w, w.W, w.N, w.G.S.C.speed,
        far, env, roi, env.S.C, feed, feed.measured()[0]))
    ready = _read(plan)['ready']
    files.add(ROOT/'PROTOCOL.md')
    files.update(Path(m.__file__) for m in (source, source.previous, source.previous.motor, train,
        source.revise, source.previous.live, source.base, source.base.fit, game.source))
    need = list(range(24))
    deck, new = build(files)
    indices = need[slot::4]
    assert indices
    rows = []
    stand = game.game.cap.opening.live.base.stand
    path = ROOT/f'games-{slot}.json.gz'
    if not replay:
        with stand.arena_context():
            env.S.C.worker([core])
            a, res = env.S.M.WORLD[0]
            game.game.cap.opening.geometry(a.model, 'stock')
            a.max_steps = 1000000
            with patch.object(w.N, 'S', far), w.N.course(a), env.S.C.NEAR.local.partner.enabled([]):
                for i in indices:
                    agent = new(i)
                    points, count = [], 0
                    while True:
                        card, shot = feed.serve(deck, i, len(points))
                        p = game.game.point(a, res, env, roi, agent, shot, card, ready, count, len(points), w.W)
                        points.append(p)
                        count = p['closing_count']
                        if p['reason'] == 'arm_fault':
                            break
                    g = dict(points=points, returns=count, complete=True, requests=agent.requests,
                             history=agent.player.memory.n)
                    rows.append(dict(i=i, game=g))
                    print(slot, i, count, flush=True)
        write(path.name, rows, files, start)
        return
    batch = train.load(path, files)
    rows = batch['rows']
    assert [r['i'] for r in rows] == indices
    start -= batch['cpu']
    with stand.arena_context(), w.G.S.C.speed.fast_court(), w.W.court(ready) as (arena, _), patch.object(
            w.N, 'S', far), w.N.course(arena), w.G.S.C.NEAR.local.partner.enabled([]):
        game.game.cap.opening.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        for r in rows:
            g, i = r['game'], r['i']
            agent = new(i)
            assert study.issue(agent, g, deck, i, ready, w.W) is None
            assert g['requests'] == agent.requests and g['history'] == agent.player.memory.n
            r['proof'] = verify.repeat(w, arena, g)
    write(f'new-{slot}.json.gz', rows, files, start)


if __name__ == '__main__':
    run(int(sys.argv[1]))
