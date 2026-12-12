"""Reactive mixture with support at the low and deep edges as well as high and wide."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from . import tt1260_low_deep as low

S = low.switch
PROFILE = 'tt1285-court-v1'
SEED = 12851212


def family(card,leg):
    if not leg:
        return 'original'
    u = np.random.default_rng([int(card['reply_seed']),leg,SEED]).random()
    return 'low' if u<.25 else 'deep' if u<.375 else 'original'


def draw(card,leg,previous,ball=None,incoming=None):
    method = family(card,leg)
    if method=='original':
        return low.pressure.draw(card,leg,previous,ball,incoming)
    return low.draw(card,leg,previous,ball,incoming,request=method)


def choose(p,target,position,velocity,now,short_ball):
    method = family(p.arena.card,p.requests[-1]['leg'])
    fn = low.pressure.choose if method=='original' else low.choose
    return fn(p,target,position,velocity,now,short_ball)


@contextmanager
def enabled(a):
    with (patch.multiple(S,PROFILE=PROFILE,draw=draw,choose=choose),
          S.enabled(a) as partner,low.wings.guard.enabled(a)):
        yield partner


def check_game(game):
    with patch.multiple(S,PROFILE=PROFILE,draw=draw):
        S.check_game(game)
