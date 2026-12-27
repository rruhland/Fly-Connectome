"""CL1930. Native games on the development roster with chronological optical carry."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import sequence_guard_screen as screen, forecast_competition as replay
from .sequence_guard_screen import base, gate, ROOT, cpu, digest, read, pins

OUT = ROOT/'games.json.gz'


def match(current, i, lessons, build, factory=gate.Match):
    bank = current.player.acquired
    ordinary = deepcopy(current, memo={id(bank): bank})
    player = factory(ordinary, lessons, build)
    player.begin((-1, 1)[i % 2])
    return player


def roster(files):
    data = json.loads(screen.OUT.read_bytes())
    assert data['advance'] and all(digest(k) == v for k, v in data['pins'].items())
    files.update((Path(__file__), Path(replay.__file__), screen.OUT, *map(Path, data['pins'])))
    lessons, build, _ = screen.learn(files)
    deck, old, locked = base.roster()
    files.update(map(Path, locked))
    ready = read(base.path('fixed', 0))['ready']
    return lessons, build, deck, old, ready


def play(agent, deck, i, ready, court, feed, judge, point):
    points, count = [], 0
    while True:
        card, shot = feed.serve(deck, i, len(points))
        p = point(*court, agent, shot, card, ready, count, len(points), judge)
        points.append(p)
        count = p['closing_count']
        if p['reason'] == 'arm_fault':
            return dict(points=points, complete=True, requests=agent.requests, returns=count,
                        history=agent.player.memory.n)


def branch(current, i, lessons, build, ready, candidates, launch, factory=gate.Match):
    for name, game in candidates.items():
        player = match(current, i, lessons, build, factory)
        mismatch = replay.reissue(player, game, ready)
        if name == 'fixed':
            first = mismatch
        if mismatch is None:
            break
    else:
        print('launch', i, first, round(cpu(), 2), flush=True)
        player = match(current, i, lessons, build, factory)
        game = launch(player)
        name = 'native'
    if first is not None:
        replay.check_prefix(candidates['fixed'], game, first)
    marks = base.audit.judge(game)
    row = dict(i=i, source=name, first=first, trials=player.trials,
               count=game['returns'], baseline=candidates['fixed']['returns'], marks=marks,
               before=base.state(current, 'fixed'), after=base.state(player, 'fixed'))
    return row, player.base, game


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from . import intercept_games as study
    assert not OUT.exists()
    files = set()
    lessons, build, deck, old, ready = roster(files)
    stock = study.game.game.cap.opening
    rows, changed = [], {}
    with study.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([2])
        arena, res = env.S.M.WORLD[0]
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        current = base.player('fixed', old)
        with patch.object(w.N, 'S', far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]):
            for i in range(24):
                if cpu() > 355:
                    break
                def launch(player):
                    return play(player, deck, i, ready, (arena, res, env, roi), feed, w.W, study.game.game.point)
                candidates = {name: read(base.path(name, i))['game'] for name in ('fixed', 'original')}
                files.add(base.path('original', i))
                r, current, g = branch(current, i, lessons, build, ready, candidates, launch)
                if r['source'] == 'native':
                    changed[i] = g
                rows.append(r)
                accepts = [(t['tick'], t['accept'], t.get('handoff')) for t in r['trials']
                           if t['accept'] is not None]
                print(i, r['source'], r['baseline'], r['count'], accepts, round(cpu(), 2), flush=True)
    screen.practice.study.save(OUT, dict(rows=rows, changed=changed, pins=pins(files), cpu=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
