"""CL1897. Matched signed full native games against the historical CL1790 arm."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

from . import rally_sensitivity as probe, rally_advance_native as play
from .rally_advance_native import cpu, digest, pins, replay, reference, audit, read


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from . import intercept_games as motor

    assert not probe.OUT.exists() and not probe.RESULT.exists()
    assert os.sched_getaffinity(0) == {2}
    assert digest(probe.PLAN) == probe.LOCK
    deck, old, locked = reference.roster()
    ready = read(reference.path('fixed', 0))['ready']
    files = {probe.PLAN, Path(probe.__file__), Path(__file__), Path(play.__file__),
             *map(Path, locked), *[reference.path('fixed', i) for i in range(6)]}
    sources = pins(files)
    stock = motor.game.game.cap.opening
    rows = []

    def save(stop=None):
        play.save(probe.OUT, dict(rows=rows, pins=sources, stop=stop, cpu=cpu()))

    with motor.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([2])
        arena, res = env.S.M.WORLD[0]
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        actor = reference.player('fixed', old)

        def game(agent, i):
            step = agent.step
            def bounded(*args):
                if cpu() > 231.:
                    raise TimeoutError
                return step(*args)
            agent.step = bounded
            points, count = [], 0
            while True:
                card, shot = feed.serve(deck, i, len(points))
                p = motor.game.game.point(arena, res, env, roi, agent, shot, card, ready,
                                          count, len(points), w.W)
                points.append(p)
                count = p['closing_count']
                if p['reason'] == 'arm_fault':
                    return dict(points=points, complete=True, requests=agent.requests,
                                returns=count, history=agent.player.memory.n)

        with patch.object(w.N, 'S', far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]):
            for i in range(6):
                zero = play.source('fixed', i, locked)
                for sign in (-1, 1):
                    if cpu() > 204.:
                        return save([i, sign, 'launch'])
                    a = play.start(actor, i)
                    before = reference.state(a, 'fixed')
                    changes = probe.instrument(a, sign)
                    print('start', i, sign, cpu(), flush=True)
                    try:
                        active = game(a, i)
                    except TimeoutError:
                        return save([i, sign, 'incomplete'])
                    replay.check_prefix(zero, active, zero['requests'][0]['tick'])
                    audit.judge(active)
                    assert len(changes) == probe.WIDTH
                    rows.append(dict(i=i, sign=sign, before=before, after=reference.state(a, 'fixed'),
                                     shifts=changes, game=active))
                    save([i, sign, 'checkpoint'])
                    print('end', active['returns'], zero['returns'], cpu(), flush=True)
                actor.begin((-1, 1)[i % 2])
                reference.resume(actor, 'fixed', i, ready, locked)
    save()


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
