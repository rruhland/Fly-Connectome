"""CL1930. Complete the predeclared comparison from the verified common prefix."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

from . import sequence_guard_transfer as previous
from .sequence_guard_transfer import ROOT, games, screen, gate, base, cpu, digest, pins, read

PLAN = ROOT/'EXTENSION.md'
LOCK = 'd1612c19946d0d3a8a16111053e489ddaee8ac98d495e15f84209cab8737b9e4'
OUT = ROOT/'conservative.json.gz'


def resume(player, prior, current, original, i, ready):
    row = prior['rows'][i]
    if row['source'] == 'native':
        trajectory = prior['changed'][str(i)]
    elif row['source'] == 'primary':
        trajectory = original['changed'][str(i)]
    else:
        trajectory = read(base.path(row['source'], i))['game']
    assert row['before'] == base.state(current, 'fixed')
    assert games.replay.reissue(player, trajectory, ready) is None
    assert player.trials == row['trials'] and row['after'] == base.state(player, 'fixed')
    return player.base


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from . import intercept_games as study
    assert digest(PLAN) == LOCK and not OUT.exists()
    files = {Path(__file__), PLAN, games.OUT, previous.OUT, Path(previous.__file__)}
    lessons, build, deck, old, ready = games.roster(files)
    prior, primary = read(previous.OUT)['tight'], read(games.OUT)
    stock = study.game.game.cap.opening
    rows, changed = list(prior['rows']), dict(prior['changed'])
    with study.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([2])
        arena, res = env.S.M.WORLD[0]
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        current = base.player('fixed', old)
        with (patch.object(w.N, 'S', far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]),
              patch.object(gate, 'select', partial(gate.select, radius=.5))):
            for i in range(len(rows)):
                player = games.match(current, i, lessons, build)
                current = resume(player, prior, current, primary, i, ready)
            print('verified', len(rows), round(cpu(), 2), flush=True)
            for i in range(len(rows), 24):
                candidates = {name: read(base.path(name, i))['game'] for name in ('fixed', 'original')}
                files.add(base.path('original', i))
                if primary['rows'][i]['source'] == 'native':
                    candidates['primary'] = primary['changed'][str(i)]

                def launch(player):
                    return games.play(player, deck, i, ready, (arena, res, env, roi), feed, w.W,
                                      study.game.game.point)

                r, current, g = games.branch(current, i, lessons, build, ready, candidates, launch)
                rows.append(r)
                if r['source'] == 'native':
                    changed[str(i)] = g
                print(i, r['source'], r['baseline'], r['count'], round(cpu(), 2), flush=True)
    screen.practice.study.save(OUT, dict(rows=rows, changed=changed, pins=pins(files), cpu=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
