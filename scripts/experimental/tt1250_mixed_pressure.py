"""A reactive mix of rising drives, high changes and wide counters."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from . import tt1182_early_partner as fast, tt1225_height_wings as wings

S = wings.switch
PROFILE = 'tt1250-mixed-pressure-v1'
SEED = 12501212


def draw(card,leg,previous,ball=None,incoming=None):
    goal = wings.draw(card,leg,previous,ball,incoming)
    if not leg:
        return goal
    rng = np.random.default_rng([int(card['reply_seed']),leg,SEED])
    _,_,z = previous['xyz'] if previous else (0.,-1.1,1.02)
    pace = -previous['velocity'][1] if previous else 3.45
    # Respond to the achieved previous shot. Faster counters follow soft
    # balls more often. Keep a chance of repeating the same kind of shot.
    pressure = .39 + .28*np.tanh(2.*(3.42-pace)) + .10*np.tanh(12.*(z-1.09))
    if rng.random()<pressure:
        return [float(wings.base_draw(card,leg,previous,ball,incoming)[0]),float(rng.uniform(-1.45,-1.15)),
                float(rng.uniform(.89,1.035)),float(rng.uniform(4.05,4.77))]
    return goal


def choose(p,target,position,velocity,now,short_ball):
    if wings.kind(target)=='regular':
        return fast.choose(p,target,position,velocity,now,short_ball)
    return wings.choose(p,target,position,velocity,now,short_ball)


@contextmanager
def enabled(a):
    with (patch.multiple(S,PROFILE=PROFILE,draw=draw,choose=choose),
          S.enabled(a) as partner,wings.guard.enabled(a)):
        yield partner


def check_game(game):
    with patch.multiple(S,PROFILE=PROFILE,draw=draw):
        S.check_game(game)
