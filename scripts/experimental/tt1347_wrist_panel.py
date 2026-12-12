"""Separate a roll adjustment from a change of monocular estimator on TT1170."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import tt1345_wrist_history as history, tt1346_wrist_ready as active
from . import tt1123_wrist_phase as phase
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

source, rig, C = history.source, history.rig, history.C
ROOT = Path('artifacts/tt1347_wrist_panel')
PLAN = ROOT/'protocol.json'
START = source.ROOT/'wrist-start.json'
CAP = 3
ROLES = ('roll', 'phase', 'both')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (active, active.so101_online, phase, phase.R)]
    files += [Path(__file__), history.PLAN, history.PUBLIC, history.GRADES, phase.FIT, C.OPTIC]
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cap=CAP, roles=ROLES, roll=active.ROLL, method='Historical development. All four TT1170 '
        'wrist-only starts after inspecting their earlier failures. Compare original '
        'record to revised waiting roll alone, TT1123 transfer alone and both. Same '
        'pregame TT1170 motor memory for each variant of each assignment, only public '
        'score updates during play. No external images during play. Three paid returns '
        'or actual arm fault. One process with 90 CPU seconds. Report all completed '
        'starts in order, paired comparisons only on common starts.'))


def path(role, i):
    return ROOT/f'{role}-{i:02}.json.gz'


def initial(games, i):
    state = games[i-1]['end'] if i else _read(START)
    assert digest_json(state) == games[i]['before']
    return state['table']


def point(env, player, memory, deck, role, i, j, previous, cap, limit):
    a, _, _, _, nominal, (stride, low, high) = env
    tracker = phase.WristPhase if role in ('phase', 'both') else phase.L.WristOnly
    vision = tracker(nominal, memory)
    card, shot = rig.T.match.serve(deck, i, j)
    player.begin_point()
    a.launch(shot, card=card)
    a.partner.reset(seed=card['seed'])
    ref = np.asarray(_read(C.S.C.NEAR.source.PLAN)['ready'])
    counter = rig.T.match.PointCounter(previous)
    rgb, tape, rows = sha256(), [], []
    for t in range(a.max_steps):
        if not t % 8 and rig.cpu() > limit:
            raise rig.Limit
        q = a.joints.copy()
        frame = None if t%2 else a.render_wrist()
        if frame is not None:
            rgb.update(frame.tobytes())
        x = vision.step(t, frame, q)
        u = player.step(x, q, ref)
        tape.append(u.tolist())
        # Evaluator logs after producing the command.
        spot = None if frame is None else C.eye.native_ball_pixels(frame)
        rows.append(dict(evaluation=np.r_[a.ball, a.velocity].tolist(),
                         estimates={role:None if x is None else x.tolist()},
                         area=None if spot is None else spot.area))
        end, truncated, info = C.O.advance(a, u)
        assert not truncated
        ref = np.clip(ref + stride*u, low, high)
        counter.observe(info['events'])
        for e in info['events']:
            if e['kind'] == 'legal_return':
                player.on_return(int(e['side']))
        if end or counter.count == cap:
            break
    else:
        raise RuntimeError('Unresolved point')
    reason = 'cap' if counter.count == cap else counter.finish()['reason']
    if reason == 'arm_fault':
        player.on_arm_failure()
    assert not player.waiting
    return dict(card=card, shot=shot, point_index=j, reason=reason, score=len(counter.times),
                counted_times=counter.times, actions=tape, trace=rows, events=list(a.events),
                placements=digest_json(a.point_placements()), rgb=rgb.hexdigest())


def play(env, fit, player, state, deck, role, i, cap, limit):
    player.restore(state)
    assert state == player.checkpoint()
    memory = C.eye.Registration(_read(fit))
    points, score = [], 0
    while True:
        with C.S.C.NEAR.local.partner.enabled([]):
            row = point(env, player, memory, deck, role, i, len(points), score, cap, limit)
        points.append(row)
        score += row['score']
        if row['reason'] in ('arm_fault', 'cap'):
            break
    assert memory.checkpoint() == _read(fit)
    return dict(index=i, role=role, before=digest_json(state), end=player.checkpoint(),
                fit=_hash(fit), points=points, returns=score)


def checked():
    p = _read(PLAN)
    assert p['cap'] == CAP and p['roles'] == list(ROLES) and p['roll'] == active.ROLL
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    return source.checked()['deck'], history.games()


def run():
    if not PLAN.exists():
        design()
    deck, games = checked()
    assert not path(ROLES[0], 0).exists()
    with rig.setup(0, 'common134') as (env, fit):
        hardware = rig.hardware(env[0])
        players = dict(roll=active.ReadyRoll(), phase=phase.L.player.OnlinePlayer())
        for i in range(len(games)):
            for role in ROLES:
                player = players['phase' if role == 'phase' else 'roll']
                game = play(env, fit, player, initial(games,i), deck, role, i, CAP, 90.)
                _write(path(role, i), dict(game, protocol=_hash(PLAN), hardware=hardware))
                print(i, role, game['returns'], rig.cpu(), flush=True)


if __name__ == '__main__':
    try:
        run()
    except rig.Limit:
        print('CPU boundary', rig.cpu())
