"""CL1852. Responsive simulated cameras and a reactive opponent on every new branch."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from . import rally_carry as policy, forecast_competition as replay
from . import fresh_effort as equipment, rally_reuse_score as audit
from .rally_advance_native import save
from .rally_carry import ROOT, DECK, ROLES, read, pins, digest
from .rally_reuse_native import cpu

LOCK = ROOT/'lock.json'
OUT = ROOT/'games.json.gz'


def inputs(study):
    files = equipment.resolve()
    files.update({Path(__file__), policy.PROTOCOL, Path(policy.__file__), Path(policy.feedback.__file__),
                  Path(equipment.__file__), Path(audit.__file__), policy.DONOR, policy.SAVED,
                  policy.SAVED.parent/'games.json', *DECK.values()})
    assert digest(policy.SAVED) == json.loads((policy.SAVED.parent/'games.json').read_bytes())['pins'][str(policy.SAVED)]
    decks = {p: json.loads(f.read_bytes())['deck'] for p, f in DECK.items()}
    _, ids, _ = study.train.training(files)
    ids = set(map(int, ids))
    fingerprints = set()
    for code in ('2427_cl909', '2428_cl914', '2429_cl930', '2430_cl1102', '2433_cl1790'):
        path = ROOT.parent/f'tt{code}_roster/allocation.json'
        files.add(path)
        roster = json.loads(path.read_bytes())['deck']['fingerprints']
        ids.update(map(int, roster))
        fingerprints.update(roster.values())
    for deck in decks.values():
        roster = deck['fingerprints']
        assert ids.isdisjoint(map(int, roster)) and fingerprints.isdisjoint(roster.values())
        ids.update(map(int, roster))
        fingerprints.update(roster.values())
    return decks, pins(files)


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from scripts.experimental.tt4_transfer_trial import _read
    from . import intercept_games as study

    assert not OUT.exists()
    decks, locked = inputs(study)
    history = policy.donors()
    ready = _read(env.S.C.NEAR.source.PLAN)['ready']
    roster = dict(rows=list(policy.schedule()), priors={k: policy.snapshot(v) for k, v in history.items()},
                  ready=ready, pins=locked)
    with LOCK.open('x') as f:
        json.dump(roster, f, sort_keys=True, indent=2)
        f.write('\n')
    states, rows, branches = {}, [], {}
    stock = study.game.game.cap.opening

    def write(stop=None):
        save(OUT, dict(lock=digest(LOCK), rows=rows, branches=branches, cpu=cpu(), stop=stop))

    def branch(actor, panel, i):
        step = actor.step

        def bounded(*args):
            if cpu() >= 675:
                raise TimeoutError
            return step(*args)

        actor.step = bounded
        points, count = [], 0
        while True:
            card, shot = feed.serve(decks[panel], i, len(points))
            p = study.game.game.point(arena, res, env, roi, actor, shot, card, ready,
                                      count, len(points), w.W)
            points.append(p)
            count = p['closing_count']
            if p['reason'] == 'arm_fault':
                return dict(points=points, returns=count, complete=True)

    core, = os.sched_getaffinity(0)
    with study.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([core])
        arena, res = env.S.M.WORLD[0]
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        with patch.object(w.N, 'S', far), w.N.course(arena), env.S.C.NEAR.local.partner.enabled([]):
            template = study.game.player(None, 'carry')
            for panel, i, role in policy.schedule():
                if role == ROLES[0]:
                    games = {}
                state = policy.start(history, states.get((panel, role)), role)
                differences = {}
                for key, game in games.items():
                    actor = policy.player(template, state, role, i)
                    diff = replay.reissue(actor, game, ready)
                    if diff is None:
                        break
                    differences[key] = diff
                else:
                    if cpu() >= 610:
                        return write([panel, i, role, 'launch'])
                    actor = policy.player(template, state, role, i)
                    try:
                        game = branch(actor, panel, i)
                    except TimeoutError:
                        return write([panel, i, role, 'unfinished'])
                    for tag, first in differences.items():
                        replay.check_prefix(games[tag], game, first)
                    key = f'{panel}-{i}-{role}'
                    path = ROOT/f'{key}.json.gz'
                    assert not path.exists()
                    save(path, game)
                    branches[key] = digest(path)
                    games[key] = game
                audit.judge(game)
                states[panel, role] = actor.player.gain
                rows.append(dict(panel=panel, i=i, role=role, key=key, before=policy.snapshot(state),
                                 after=policy.snapshot(actor.player.gain), requests=actor.requests,
                                 history=actor.player.memory.n, differences=differences))
                print(panel, i, role, key, game['returns'], round(cpu(), 2), flush=True)
                write()
    write()


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
