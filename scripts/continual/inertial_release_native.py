"""CL1665. Paired full games with active vision and native reactive physics."""
from pathlib import Path
import os
import sys
from unittest.mock import patch

from . import inertial_release as policy
from .table_context import cpu, forks, scoring, PANELS

ROOT = policy.ROOT
SOURCE = PANELS[914]
MOTOR = '8110fab6467f8fcdc4a969d659c51abec1650acaeb491f6014646072470fdb2d'


def create(study, games, i, memory):
    agent = study.game.player(None, 'carry')
    forks.restore(agent, games, i)
    return policy.Player(agent, memory)


def play(arena, res, env, roi, study, ready, feed, witness, player, deck, i, original):
    points, count = [], 0
    while True:
        card, shot = feed.serve(deck, i, len(points))
        p = study.game.game.point(arena, res, env, roi, player, shot, card, ready,
                                  count, len(points), witness.W)
        p['opponent'] = [{k:r.get(k) for k in ('leg','family','selected_index','selected_sector')}
                         for r in arena.partner.requests]
        points.append(p)
        count = p['closing_count']
        if p['reason'] == 'arm_fault':
            break
    old = original['points'][0]
    now = points[0]
    t = original['requests'][0]['recovery']
    assert now['card'] == old['card'] and now['shot'] == old['shot']
    assert old['obs'][:t+1] == now['obs'][:t+1] and old['actions'][:t] == now['actions'][:t]
    return dict(i=i, points=points, returns=count, complete=True, requests=player.requests,
                log=player.log, history=player.agent.player.memory.n,
                changed=count != original['returns'], proof=None)


def run():
    protocol = ROOT/'PROTOCOL.md'
    assert scoring.digest(protocol) == policy.LOCK
    assert scoring.digest(policy.__file__) == MOTOR
    out = ROOT/'trials.json.gz'
    if out.exists():
        raise FileExistsError(out)
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from scripts.experimental.tt4_transfer_trial import _read, _write
    from . import intercept_games as study, stroke_replication_deck as roster
    from . import grip_play_replay as verify

    plan = env.S.C.NEAR.source.PLAN
    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    files = {Path(__file__), protocol, plan}
    files.update(Path(m.__file__) for m in (policy, forks, scoring, study, study.train,
        study.game, study.game.game, study.motor, study.live, study.revise, verify, feed,
        w, w.W, w.N, far, env, env.S.C, roi, roi.ROI, stock, stand))
    ready = _read(plan)['ready']
    games = study.train.load(SOURCE, files)['games']
    deck = study.train.load(roster.DECK, files)['deck']
    memory = {mode:policy.Response(mode) for mode in policy.MODES}
    rows = []
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    with study.context(), stand.arena_context():
        env.S.C.worker([core])
        a, res = env.S.M.WORLD[0]
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        limits = [v[:5].tolist() for v in res[2:]]
        pins = {str(p.resolve().relative_to(Path.cwd())):scoring.digest(p) for p in files}

        def record():
            _write(out, dict(rows=rows, cpu=cpu(), pins=pins, limits=limits))

        with patch.object(w.N, 'S', far), w.N.course(a), env.S.C.NEAR.local.partner.enabled([]):
            for i in range(12):
                if cpu() >= 345:
                    break
                for mode in policy.MODES:
                    if cpu() >= 385:
                        break
                    player = create(study, games, i, memory[mode])
                    row = play(a, res, env, roi, study, ready, feed, w, player, deck, i, games[i])
                    rows.append(dict(row, mode=mode))
                    print(i, mode, games[i]['returns'], row['returns'], round(cpu(), 2), flush=True)
                    if mode == 'rigid' or cpu() >= 375:
                        record()
            record()
            for row in sorted(rows, key=lambda r: not r['changed']):
                if cpu() >= 402:
                    break
                row['proof'] = verify.repeat(w, a, row)
                print('replay', row['i'], row['mode'], round(cpu(), 2), flush=True)
            record()


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run()
