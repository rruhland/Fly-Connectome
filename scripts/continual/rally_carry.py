"""CL1852. Carry one optical scalar while preserving the direct joint motor."""
from copy import deepcopy
from pathlib import Path

import numpy as np

from . import packet_revision as feedback
from .rally_reuse_screen import pins, digest, read

ROOT = Path('artifacts/cl1852_rally_carry')
PROTOCOL = ROOT / 'PROTOCOL.md'
DECK = {k: ROOT.parent/f'tt{n}_cl{k}_roster/allocation.json' for n, k in [(2424, 624), (2425, 651)]}
DONOR = ROOT.parent/'cl930_pace_games/original/live-1.json.gz'
SAVED = ROOT.parent/'cl1846_return_effect/branch-6.json.gz'
ROLES = ('carry', 'fixed', 'reset', 'miss', 'cold')


def update(gain, request, check=True):
    r = request['revision']
    if check:
        assert r['gain'] == gain.read()
    if 'later' not in r:
        return False
    assert r['learned_at'] >= feedback.K
    gain.update(r['weight']*np.array(r['delta']), np.subtract(r['later'], request['choice']['f']))
    return True


def donors():
    """Only emitted forecasts and subsequent public measurements enter the regression."""
    games = read(DONOR)['games'][:7]
    win = read(SAVED)
    assert games[6]['points'][0]['card'] == win['points'][0]['card']
    history = {}
    for k, final in [('saved', win), ('lost', games[6])]:
        gain = feedback.Gain()
        seen = 0
        for game in games[:6]+[final]:
            for request in game['requests']:
                seen += update(gain, request)
            assert seen == game['history']
        history[k] = gain
    return history


def initial(history, role):
    if role not in ROLES:
        raise ValueError(role)
    if role == 'cold':
        return feedback.Gain()
    gain = deepcopy(history['saved'])
    if role == 'miss':
        # Equal strength. No change of norm or memory of the latest sample.
        gain.cross = gain.norm*history['lost'].read()
    return gain


def schedule():
    for i in range(8):
        for panel in DECK:
            for role in ROLES:
                yield panel, i, role


def start(history, old, role):
    return initial(history, role) if old is None or role == 'reset' else deepcopy(old)


def player(template, state, role, i):
    """Copy the acquired bank by reference and use an independent mutable scalar."""
    shared = template.player.acquired
    agent = deepcopy(template, memo={id(shared): shared})
    agent.player.gain = deepcopy(state)
    if role == 'fixed':
        # Any mode other than initial, unit or carry uses gain but never updates it.
        agent.player.mode = 'frozen'
    agent.begin((-1, 1)[i % 2])
    return agent


def snapshot(gain):
    return dict(**vars(gain), value=gain.read())
