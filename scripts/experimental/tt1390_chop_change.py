"""React to the last shot with slower chops, varied spin and a possible fast reply."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from . import tt1368_backspin_probe as cut

R = cut.S
PROFILE = 'tt1390-chop-change-v1'
SEED = 13901212
base_direction = R.direction


def executed(req):
    """An attempted chop followed by an ordinary fallback does not trigger a drive."""
    return req.get('style') == 'chop' and 'post_component' in (req.get('preview') or {})


def select(card, leg, target, history, previous):
    """Use only preceding shot observations, opponent requests and a fresh seeded draw."""
    rng = np.random.default_rng([int(card['reply_seed']), leg, SEED])
    repeat, change, axis, sign = rng.random(4)
    far, table = history
    if leg > 1 and executed(previous) and repeat < .87:
        # Either lift out of the cut or counter the side component.
        side = 'side+' if sign < .5-.43*np.tanh(table[2]/8.) else 'side-'
        return 'drive', 'top' if axis < .48 else side
    brush = base_direction(card, leg, target, history)
    p = .20 + .11*np.tanh(table[0]/15.) + .09*np.tanh(3.60-target[3])
    if target[2] >= 1.25 or abs(far[2]) > 12.:
        p *= .40
    if brush == 'back' or change < p:
        return 'chop', 'back'
    return 'normal', brush


def quicker(p, windows, target, request):
    """Generate faster, lower drive proposals after a completed chop."""
    goal = np.array(target)
    goal[3] = max(4.46, goal[3])
    goal[2] = np.clip(goal[2], .94, 1.04)
    return cut.base_proposals(p, windows, goal, request)


def favor_drive(p, target, req, departure, flight, depth):
    scored = cut.base_evaluate(p, target, req, departure, flight, depth)
    if scored is None:
        return None
    cost, forecast = scored
    at = flight[np.argmin(abs(flight[:, 2]+1.10))]
    # Include flight time and the distance from the near bounce to the receiver.
    pickup = max(0., flight[0, 2] - forecast['expected_receive'][1])
    return cost + 13.*at[5] + 12.*at[0] + 8.*pickup, forecast


def choose(p, target, position, velocity, now, short_ball):
    req = p.requests[-1]
    leg = req['leg']
    if 'spin_reading' not in req:
        req['spin_reading'] = R.observed(p.arena.events, req['time_s'])
    style, brush = select(p.arena.card, leg, req['target'], req['spin_reading'], p.requests[leg-1])
    req['style'] = style
    args = p, target, position, velocity, now, short_ball
    if style == 'normal':
        return R.choose(*args)
    proposals, evaluate = ((cut.chop, cut.favor_backspin) if style == 'chop' else
                           (quicker, favor_drive))
    with (patch.object(R.B, 'proposals', proposals), patch.object(R, 'evaluate', evaluate),
          patch.object(R, 'direction', lambda *_: brush)):
        return R.choose(*args)


@contextmanager
def enabled(arena):
    with (patch.multiple(R.S, PROFILE=PROFILE, draw=R.C.draw, choose=choose),
          R.S.enabled(arena) as partner, R.B.search.guard.enabled(arena)):
        yield partner


def check_game(game):
    with patch.multiple(R.S, PROFILE=PROFILE, draw=R.C.draw):
        R.S.check_game(game)
    for point in game['points']:
        placements = point['placements']
        for req in placements['requested'][1:]:
            leg = req['leg']
            if 'spin_reading' not in req and leg >= len(placements['delivered']):
                continue
            prior = placements['requested'][leg-1]
            history = R.observed(point['events'], req['time_s'])
            assert req['spin_reading'] == history
            assert (req['style'], req.get('brush')) == select(
                point['card'], leg, req['target'], history, prior)
