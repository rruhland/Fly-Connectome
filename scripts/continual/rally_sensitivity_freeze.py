"""CL1897. Selected optical freeze on the largest gain in the paired pilot."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import rally_sensitivity as probe, rally_advance_native as play
from .rally_advance_native import cpu, digest, pins, reference, read, audit, replay

PLAN = probe.ROOT/'FREEZE.md'
LOCK = 'c6cef440f42751ad1e40fd418b9467423ff590fa2efcdaf1b5af078c9c81cc9c'
OUTPUT = probe.ROOT/'frozen.json.gz'


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from . import intercept_games as motor
    assert digest(PLAN) == LOCK and not OUTPUT.exists()
    results = json.loads(probe.RESULT.read_text())
    assert all(digest(k) == v for k, v in results['pins'].items())
    inputs = pins({Path(__file__), PLAN, probe.RESULT})
    reference_games = [read(reference.path('fixed', i)) for i in range(6)]
    ready = reference_games[0]['ready']
    deck = json.loads(reference.DECK.read_text())['deck']
    old = read(reference.screen.PRACTICE)['games']
    live = {r['sign']: r['game'] for r in read(probe.OUT)['rows'] if r['i'] == 5}
    live[0] = reference_games[5]['game']
    matches = {r['sign']: r['frozen_mismatch'] for r in results['rows'] if r['i'] == 5}
    stock, rows = motor.game.game.cap.opening, []

    def save(stop=None):
        play.save(OUTPUT, dict(rows=rows, stop=stop, pins=inputs, cpu=cpu()))

    with motor.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([2])
        arena, res = env.S.M.WORLD[0]
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        actor = reference.player('fixed', old)
        for i in range(5):
            actor.begin((-1, 1)[i % 2])
            assert replay.reissue(actor, reference_games[i]['game'], ready) is None
        assert reference.state(actor, 'fixed') == reference_games[5]['before']

        def agent(sign):
            a = play.start(actor, 5)
            if sign:
                probe.instrument(a, sign)
            a.player.gain.update = lambda *args: None
            return a

        def game(a):
            step = a.step
            def bounded(*args):
                if cpu() > 78.:
                    raise TimeoutError
                return step(*args)
            a.step = bounded
            points, count = [], 0
            while True:
                card, shot = feed.serve(deck, 5, len(points))
                pt = motor.game.game.point(arena, res, env, roi, a, shot, card, ready,
                                           count, len(points), w.W)
                points.append(pt)
                count = pt['closing_count']
                if pt['reason'] == 'arm_fault':
                    return dict(points=points, complete=True, requests=a.requests, returns=count,
                                history=a.player.memory.n)

        with patch.object(w.N, 'S', far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]):
            for sign in (0, 1, -1):
                if cpu() > 62.:
                    return save([sign, 'launch'])
                print('begin', sign, cpu(), flush=True)
                try:
                    g = game(agent(sign))
                except TimeoutError:
                    return save([sign, 'incomplete'])
                replay.check_prefix(live[sign], g, matches[sign])
                assert replay.reissue(agent(sign), g, ready) is None
                rows.append(dict(sign=sign, game=g, check=audit.judge(g)))
                print('end', sign, g['returns'], cpu(), flush=True)
    save()


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
