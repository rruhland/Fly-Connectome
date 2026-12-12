"""Regenerate each TT1054 first decision through its outcome from fresh RGB.

Use only the previous assignment's checkpoint. Compare with the original tape
after producing the live commands, up to one legal return or a real arm fault.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import tt1054_wrist_streaks as race
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

C = race.C
ROLES = ('wrist', 'online')


def play(env, deck, i, role, player, memory):
    arena, pair, _, rig, nominal, (stride, low, high) = env
    points = []
    while True:
        j = len(points)
        card, shot = race.match.serve(deck, i, j)
        player.begin_point()
        arena.launch(shot, card=card)
        arena.partner.reset(seed=card['seed'])
        eye = (race.live.WristOnly(nominal, memory) if role == 'wrist'
               else C.eye.WristVision(rig.fixed['left'], nominal, C.OPTIC, memory=memory))
        reference = np.array(_read(C.S.C.NEAR.source.PLAN)['ready'])
        actions, observations = [], []
        counter = race.match.PointCounter(0)
        rgb = sha256()
        for t in range(arena.max_steps):
            q = arena.joints.copy()
            if t % 2:
                frames = None
            elif role == 'wrist':
                frames = arena.render_wrist()
                rgb.update(frames.tobytes())
            else:
                frames = C.capture(pair)
                rgb.update(frames['left'].tobytes())
                rgb.update(frames['wrist'].tobytes())
            x = eye.step(t, frames, q)
            u = player.step(x, q, reference)
            observations.append([q.tolist(), reference.tolist(), None if x is None else x.tolist()])
            actions.append(u.tolist())
            end, cap, info = C.O.advance(arena, u)
            assert not cap
            reference = np.clip(reference + stride*u, low, high)
            counter.observe(info['events'])
            for event in info['events']:
                if event['kind'] == 'legal_return':
                    player.on_return(int(event['side']))
            if counter.count or end:
                break
        else:
            raise RuntimeError('Opening did not resolve')
        reason = counter.finish()['reason'] if end else 'first_return'
        if reason == 'arm_fault':
            player.on_arm_failure()
        points.append(dict(launch=card['id'], controls=len(actions), rgb=rgb.hexdigest(),
                           observations=digest_json(observations), actions=digest_json(actions),
                           events=digest_json(arena.events), event_count=len(arena.events),
                           end=end, reason=reason))
        if counter.count or reason == 'arm_fault':
            assert not player.waiting
            return points


def verify(env, deck, role, index, player):
    motor = _read(race.live.player.DEFAULT)
    prior = _read(C.START)
    if index:
        previous = _read(race.path(role, index-1))
        assert previous['protocol'] == _hash(race.PLAN) and previous['complete']
        motor, prior = previous['end'], previous['registration']
    player.restore(motor)
    memory = C.eye.Registration(prior)
    before = digest_json([player.memory.state(), memory.checkpoint()])
    with C.S.C.NEAR.local.partner.enabled([]):
        points = play(env, deck, index, role, player, memory)
    after = digest_json([player.memory.state(), memory.checkpoint()])
    # The target tape is opened only after independent live action generation.
    source = race.path(role, index)
    game = _read(source)
    assert game['protocol'] == _hash(race.PLAN) and game['before'] == before
    assert game['complete'] and game['index'] == index and game['role'] == role
    for k, row in enumerate(points):
        old = game['points'][k]
        assert row['launch'] == old['card']['id']
        assert row['actions'] == digest_json(old['actions'][:row['controls']])
        assert row['events'] == digest_json(old['events'][:row['event_count']])
        assert row['end'] == (row['controls'] == len(old['actions']))
        if row['end']:
            assert row['reason'] == old['reason'] and row['rgb'] == old['rgb']
    if points[-1]['reason'] == 'arm_fault':
        assert game['returns'] == 0
        assert after == digest_json([game['end']['state'], game['registration']])
    else:
        assert game['returns'] >= 1 and points[-1]['reason'] == 'first_return'
    item = dict(index=index, role=role, protocol=game['protocol'], source=_hash(source),
                script=_hash(Path(__file__)), points=points, before=before, after=after,
                accepted_pairs=memory.count - prior['count'],
                controls=sum(p['controls'] for p in points))
    _write(race.ROOT/f'prefix-{role}-{index:02}.json', item)
    print(role, index, item['controls'], item['accepted_pairs'], points[-1]['reason'], flush=True)


def run(core, indices):
    for f in (race.PLAN, race.live.PLAN, C.PLAN):
        assert all(_hash(Path(k)) == h for k, h in _read(f)['pins'].items())
    deck = _read(race.PLAN)['deck']
    with C.world(core) as env:
        for role in ROLES:
            for i in indices:
                verify(env, deck, role, i, race.live.player.OnlinePlayer())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('indices', type=int, nargs='+', choices=range(race.N))
    parser.add_argument('--core', type=int, default=4)
    args = parser.parse_args()
    run(args.core, args.indices)
