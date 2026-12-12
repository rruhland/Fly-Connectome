"""Target fast deep left practice with regulation physical replies only."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from . import tt1225_height_wings as search

S = search.switch
SEED = 13001212
PROFILE = 'tt1300-left-drive-v1'


def draw(card, leg, previous, ball=None, incoming=None):
    if not leg:
        return search.base_draw(card, 0, previous, ball, incoming)
    rng = np.random.default_rng([int(card['reply_seed']), leg, SEED])
    return [-rng.uniform(.235, .362), -rng.uniform(1.465, 1.555),
            rng.uniform(.948, 1.004), rng.uniform(3.94, 4.59)]


def choose(p, target, position, velocity, now, short_ball):
    """Prefer a low left drive through a timed patch after a deep bounce."""
    def drive(path, group):
        if len(path) < 2 or path[-1, 2] > -1.48:
            return None
        x, _, z, _, vy, _ = path[np.argmin(abs(path[:, 2]+1.51)), 1:7]
        if x >= -.218 or not (.91 <= z < 1.023) or -vy < 3.65:
            return None
        return S.certificate(p, path)

    native = S.bounce

    def deep(*args, **kwargs):
        impact = native(*args, **kwargs)
        return impact if impact is not None and impact[1] < -.765 else None

    args = p, target, position, velocity, now, short_ball
    with (patch.multiple(search, kind=lambda _: 'drive', special=drive),
          patch.object(S, 'bounce', deep)):
        stroke, note = search.choose(*args)
    if stroke is None and note['windows']:
        stroke, note = search.base_search(*args)
        note.update(unrestricted=True)
    return stroke, note


@contextmanager
def enabled(arena):
    with (patch.multiple(S, PROFILE=PROFILE, draw=draw, choose=choose),
          S.enabled(arena) as partner, search.guard.enabled(arena)):
        yield partner


def check_game(game):
    with patch.multiple(S, PROFILE=PROFILE, draw=draw):
        S.check_game(game)
