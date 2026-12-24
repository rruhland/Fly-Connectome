"""CL911. Simulate only the games without a fully identical trajectory."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import intercept_reset as study
from .intercept_reset import ROOT, train, game, verify, _read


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
    need = [r['i'] for r in train.load(ROOT/'screen.json.gz', files)['rows'] if not r['match']]
    deck, new = study.build(files)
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
        study.write(path.name, rows, files, start)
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
    study.write(f'new-{slot}.json.gz', rows, files, start)


if __name__ == '__main__':
    run(int(sys.argv[1]))
