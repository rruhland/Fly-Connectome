"""CL1819. Collect complete native games after an early velocity revision."""
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from . import fresh_effort as reference, rally_advance as policy
from . import forecast_competition as replay
from .fresh_effort import audit, read, cpu, pins, digest
from .rally_advance import ROOT, ROLES

OUT = ROOT/'records.json.gz'
PLAN = ROOT/'PROTOCOL.md'
BASELINES = ('fixed', 'original')


def save(path, data):
    buf = json.dumps(data, allow_nan=False, separators=(',', ':')).encode()
    temp = path.with_suffix('.partial')
    temp.write_bytes(gzip.compress(buf, compresslevel=3, mtime=0))
    temp.replace(path)


def player(role, games):
    base = reference.player('fixed', games)
    return policy.attach(base, policy.practice(games), role)


def snapshot(a):
    p = a.player
    return dict(scalar=vars(p.gain).copy(), lessons=p.memory.n, optical=p.optical.n)


def start(agent, i):
    bank = agent.player.acquired
    clone = deepcopy(agent, memo={id(bank): bank})
    clone.begin((-1, 1)[i % 2])
    return clone


def source(role, i, locked):
    record = read(reference.path(role, i))
    assert record['i'] == i and record['role'] == role and record['pins'] == locked
    return record['game']


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from scripts.experimental.tt4_transfer_trial import _read
    from . import intercept_games as study

    assert not OUT.exists()
    deck, old, locked = reference.roster()
    files = {*map(Path, locked), PLAN, Path(__file__), Path(reference.__file__),
             Path(policy.__file__), Path(policy.camera.__file__), Path(policy.camera.cam.__file__)}
    files.update(reference.path(k, i) for k in BASELINES for i in range(24))
    fixed = pins(files)
    ready = _read(env.S.C.NEAR.source.PLAN)['ready']
    core, = os.sched_getaffinity(0)
    stock = study.game.game.cap.opening
    rows, paths = [], {}

    def checkpoint(stop=None):
        save(OUT, dict(ready=ready, rows=rows, pins=fixed, branches=paths, stop=stop, cpu=cpu()))

    with study.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([core])
        arena, res = env.S.M.WORLD[0]
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        players = {r: player(r, old) for r in ROLES}

        def play(agent, i):
            step = agent.step

            def limited(*args):
                if cpu() > 835:
                    raise TimeoutError
                return step(*args)

            agent.step = limited
            points, count = [], 0
            while True:
                card, shot = feed.serve(deck, i, len(points))
                p = study.game.game.point(arena, res, env, roi, agent, shot, card, ready,
                                          count, len(points), w.W)
                points.append(p)
                count = p['closing_count']
                if p['reason'] == 'arm_fault':
                    del agent.step
                    return dict(points=points, complete=True, requests=agent.requests,
                                returns=count, history=agent.player.memory.n)

        with patch.object(w.N, 'S', far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]):
            for i, card in enumerate(deck['assessment']):
                games = {r: source(r, i, locked) for r in BASELINES}
                assert all(g['points'][0]['card'] == card for g in games.values())
                for role in ROLES:
                    before = snapshot(players[role])
                    for key, game in games.items():
                        a = start(players[role], i)
                        mismatch = replay.reissue(a, game, ready)
                        if key == 'fixed':
                            first = mismatch
                        if mismatch is None:
                            break
                    else:
                        if cpu() > 785:
                            return checkpoint([i, role, 'launch'])
                        key = f'{role}-{i}'
                        path = ROOT/f'{key}.json.gz'
                        assert not path.exists()
                        print('begin', key, first, round(cpu(), 2), flush=True)
                        a = start(players[role], i)
                        try:
                            game = play(a, i)
                        except TimeoutError:
                            return checkpoint([i, role, 'incomplete'])
                        games[key] = game
                        save(path, game)
                        paths[key] = digest(path)
                    if first is not None:
                        replay.check_prefix(games['fixed'], game, first)
                    audit.judge(game)
                    players[role] = a
                    rows.append(dict(i=i, role=role, source=key, first=first, requests=a.requests,
                                     before=before, after=snapshot(a)))
                    print(i, role, key, game['returns'], games['fixed']['returns'],
                          snapshot(a)['optical'], round(cpu(), 2), flush=True)
                checkpoint()
    checkpoint()


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
    print('cpu', cpu(), flush=True)
