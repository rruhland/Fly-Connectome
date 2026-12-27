"""CL1829. Compare the smoother direct movement on complete native launches."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from . import rally_advance_native as study, reply_effect_smooth as smooth
from .rally_advance_native import cpu, read, digest, pins, replay, reference, audit
from .reply_effect_smooth import ROOT, GAME, PLAN

SOURCE = study.ROOT/'results.json'


def inputs():
    data = json.loads(SOURCE.read_bytes())
    files = {Path(__file__), Path(smooth.__file__), PLAN, SOURCE, *map(Path, data['pins'])}
    assert all(digest(k) == v for k, v in data['pins'].items())
    return pins(files), read(study.OUT)


def baselines(i, locked, prior):
    options = {k: study.source(k, i, locked) for k in study.BASELINES}
    row = prior['rows'][3*i+2]
    assert row['i'] == i and row['role'] == 'raw'
    key = row['source']
    game = options[key] if key in options else read(study.ROOT/f'{key}.json.gz')
    options['raw'] = dict(game, requests=row['requests'], history=row['after']['lessons'])
    return options


def play():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from . import intercept_games as motor

    assert not GAME.exists()
    fixed, prior = inputs()
    ready = prior['ready']
    deck, old, locked = reference.roster()
    stock = motor.game.game.cap.opening
    core, = os.sched_getaffinity(0)
    records = []
    branches = {}

    def save(stop=None):
        study.save(GAME, dict(pins=fixed, ready=ready, rows=records, branches=branches, stop=stop, cpu=cpu()))

    with motor.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([core])
        arena, res = env.S.M.WORLD[0]
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        player = study.player('raw', old)

        def live(agent, i):
            original = agent.step

            def bounded(*args):
                if cpu() > 400:
                    raise TimeoutError
                return original(*args)

            agent.step = bounded
            points, count = [], 0
            while True:
                card, shot = feed.serve(deck, i, len(points))
                p = motor.game.game.point(arena, res, env, roi, agent, shot, card, ready,
                                          count, len(points), w.W)
                points.append(p)
                count = p['closing_count']
                if p['reason'] == 'arm_fault':
                    del agent.step
                    return dict(points=points, complete=True, requests=agent.requests,
                                returns=count, history=agent.player.memory.n)

        with (patch.object(w.N, 'S', far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]),
              patch.object(study.policy, 'resume', smooth.resume)):
            for i in range(24):
                options = baselines(i, locked, prior)
                before = study.snapshot(player)
                for key in ('raw', 'fixed', 'original'):
                    game = options[key]
                    a = study.start(player, i)
                    mismatch = replay.reissue(a, game, ready)
                    if key == 'raw':
                        first = mismatch
                    if mismatch is None:
                        break
                else:
                    if cpu() > 365:
                        return save([i, 'launch'])
                    key = f'smooth-{i}'
                    file = ROOT/f'{key}.json.gz'
                    assert not file.exists()
                    a = study.start(player, i)
                    try:
                        game = live(a, i)
                    except TimeoutError:
                        return save([i, 'incomplete'])
                    study.save(file, game)
                    branches[key] = digest(file)
                if first is not None:
                    replay.check_prefix(options['raw'], game, first)
                audit.judge(game)
                player = a
                records.append(dict(i=i, source=key, first=first, before=before,
                                    after=study.snapshot(a), requests=a.requests))
                print(i, key, game['returns'], options['raw']['returns'], round(cpu(), 2), flush=True)
                save()
    save()


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    play()
