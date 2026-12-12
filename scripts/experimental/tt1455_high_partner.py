"""Request fast rising central replies on the regulation TT1300 practice course."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from . import tt1225_height_wings as search

S = search.switch
PROFILE = 'tt1455-fast-high-center-v1'
SEED = 14551212


def draw(card, leg, previous, ball=None, incoming=None):
    if not leg:
        return search.base_draw(card, leg, previous, ball, incoming)
    rng = np.random.default_rng([int(card['reply_seed']), leg, SEED])
    return [rng.uniform(-.105, .105), -rng.uniform(1.26, 1.34),
            rng.uniform(1.25, 1.315), rng.uniform(3.78, 4.12)]


def rising(path):
    """Prefer a rising ball before the receive line, with a margin for camera error."""
    if len(path) < 2:
        return False
    x, y, z, vx, vy, vz = path[:, 1:7].T
    crossing = x + vx*(-1.53-y)/np.minimum(-.1, vy)
    return bool(np.any((y < -.55) & (y > -1.14) & (z > 1.125)
                       & (vz > .3) & (vy < -3.65) & (abs(crossing) < .16)))


def choose(p, target, position, velocity, now, short_ball):
    def special(path, group):
        return S.certificate(p, path) if rising(path) else None

    with patch.object(search, 'special', special):
        return search.choose(p, target, position, velocity, now, short_ball)


@contextmanager
def enabled(arena):
    with (patch.multiple(S, PROFILE=PROFILE, draw=draw, choose=choose),
          S.enabled(arena) as partner, search.guard.enabled(arena)):
        yield partner


def check_game(game):
    with patch.multiple(S, PROFILE=PROFILE, draw=draw):
        S.check_game(game)
