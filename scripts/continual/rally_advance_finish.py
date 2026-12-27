"""CL1819. Optional post-cutoff completion, with the whole original archive retained."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

from . import rally_advance_native as play
from .rally_advance_native import (ROOT, OUT, ROLES, BASELINES, reference, replay, read, audit,
                                   save, snapshot, source, pins, digest, cpu)

CUTOFF = ROOT/'cutoff.json.gz'
PLAN = ROOT/'EXTENSION.md'


def run():
    original = read(OUT)
    if original['stop'] is None:
        return
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from . import intercept_games as study

    assert all(digest(k) == v for k, v in original['pins'].items())
    deck, old, locked = reference.roster()
    ready = original['ready']
    if not CUTOFF.exists():
        os.link(OUT, CUTOFF)
    assert digest(OUT) == digest(CUTOFF)
    n = len(original['rows'])
    core, = os.sched_getaffinity(0)
    stock = study.game.game.cap.opening
    records = original['rows']
    branches = original['branches']
    with study.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([core])
        arena, res = env.S.M.WORLD[0]
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        players = {r: play.player(r, old) for r in ROLES}

        def live(agent, i):
            points, count = [], 0
            while True:
                card, shot = feed.serve(deck, i, len(points))
                p = study.game.game.point(arena, res, env, roi, agent, shot, card, ready,
                                          count, len(points), w.W)
                points.append(p)
                count = p['closing_count']
                if p['reason'] == 'arm_fault':
                    return dict(points=points, complete=True, requests=agent.requests,
                                returns=count, history=agent.player.memory.n)

        with patch.object(w.N, 'S', far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]):
            for i in range(24):
                known = {r: source(r, i, locked) for r in BASELINES}
                for j, role in enumerate(ROLES):
                    idx = i*len(ROLES)+j
                    prev = players[role]
                    if idx < n:
                        row = records[idx]
                        assert (row['i'], row['role'], row['before']) == (i, role, snapshot(prev))
                        key = row['source']
                        if key not in known:
                            file = ROOT/f'{key}.json.gz'
                            assert digest(file) == branches[key]
                            known[key] = read(file)
                        a = play.start(prev, i)
                        assert replay.reissue(a, known[key], ready) is None
                        assert snapshot(a) == row['after'] and a.requests == row['requests']
                        players[role] = a
                        continue
                    for key, game in known.items():
                        a = play.start(prev, i)
                        mismatch = replay.reissue(a, game, ready)
                        if key == 'fixed':
                            first = mismatch
                        if mismatch is None:
                            break
                    else:
                        key = f'{role}-{i}'
                        file = ROOT/f'{key}.json.gz'
                        assert not file.exists()
                        a = play.start(prev, i)
                        game = live(a, i)
                        known[key] = game
                        save(file, game)
                        branches[key] = digest(file)
                    if first is not None:
                        replay.check_prefix(known['fixed'], game, first)
                    audit.judge(game)
                    players[role] = a
                    records.append(dict(i=i, role=role, source=key, first=first, requests=a.requests,
                                        before=snapshot(prev), after=snapshot(a)))
                    print(i, role, key, game['returns'], round(cpu(), 2), flush=True)
    original['pins'].update(pins({CUTOFF, Path(__file__), PLAN}))
    original['extension'] = dict(stop=original['stop'], rows=n, cutoff_cpu=original['cpu'], cpu=cpu())
    original['stop'] = None
    original['cpu'] += cpu()
    save(OUT, original)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
