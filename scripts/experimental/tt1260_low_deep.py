"""Reactive low and deep deliveries using TT1225's native candidate search."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from . import tt1250_mixed_pressure as pressure

wings, switch = pressure.wings, pressure.S
PROFILE = 'tt1260-low-deep-v1'
SEED = 12601212
# Representative independently attained TT261 and TT273 low poses on both sides.
LOW = ((-.353, -1.098, .896), (-.177, -1.242, .933), (-.184, -1.101, .893),
       (-.238, -1.034, .944), (.143, -1.041, .943), (.253, -1.137, .911),
       (.332, -1.213, .875), (.317, -1.192, .880))


def draw(card, leg, previous, ball=None, incoming=None, *, request=None):
    """React to the previous arrival and return. Allow explicit low or deep calls."""
    goal = wings.base_draw(card, leg, previous, ball, incoming)
    if not leg:
        return goal
    rng = np.random.default_rng([int(card['reply_seed']), leg, SEED])
    z = previous['xyz'][2] if previous else 1.02
    low = .50 + .26*np.tanh(10.*(z-1.015))
    if request is None:
        request = 'low' if rng.random() < low else 'deep'
    side = 1 if goal[0] > 0 else -1
    if request == 'low':
        anchors = [a for a in LOW if side*a[0] > 0]
        center = np.array(anchors[int(rng.integers(len(anchors)))])
        d = np.array([.017, .021, .012])
        xyz = rng.uniform(center-d, np.minimum(center+d, [1., 0., .948]))
        return [*xyz.tolist(), float(rng.uniform(2.92, 4.60))]
    if request != 'deep':
        raise ValueError('Expected low or deep request')
    # TT256 is widest just beyond the table. TT273 extends the right side.
    width = rng.uniform(.185, .259) if rng.random() < .67 else rng.uniform(.025, .185)
    return [side*width, -rng.uniform(1.610, 1.665), rng.uniform(1.018, 1.094),
            rng.uniform(2.67, 4.33)]


def kind(goal):
    if goal[1] < -1.60:
        return 'deep'
    if goal[2] < .95:
        return 'low'
    raise ValueError('Use TT1260 choose only for TT1260 targets')


def covers(group, xyz):
    return xyz[1] < -1.60 if group == 'deep' else xyz[2] < .95


def special(path, group):
    """Respect TT1015 precedence for timed witnesses even when boxes overlap."""
    if len(path) < 2 or not covers(group, path[:, 1:4].min(axis=0)):
        return None
    keys, lo, hi = switch.regions()
    xyz = path[:, 1:4]
    valid = np.all((lo <= xyz.max(axis=0)) & (hi >= xyz.min(axis=0)), axis=1)
    atlas = switch.cells.atlas()
    found = False
    for i in np.flatnonzero(valid):
        proof = atlas.screen(path, keys[i])
        if proof:
            if covers(group, proof['state'][1:4]):
                return dict(proof, atlas='TT273')
            found = True
    if found:
        return None
    stock = switch.cells.stock.atlas()
    proof = stock.inner.screen(path)
    if proof:
        return dict(proof, atlas='TT256') if covers(group, proof['state'][1:4]) else None
    for sector in switch.cells.stock.BOUNDS:
        proof = stock.screen(path, sector)
        if proof:
            return dict(proof, atlas='TT261', sector=sector) if covers(group, proof['state'][1:4]) else None
    return None


def choose(p, target, position, velocity, now, short_ball):
    with patch.multiple(wings, kind=kind, special=special):
        stroke, report = wings.choose(p, target, position, velocity, now, short_ball)
    return stroke, report


@contextmanager
def enabled(arena):
    with (patch.multiple(switch, PROFILE=PROFILE, draw=draw, choose=choose),
          switch.enabled(arena) as partner, wings.guard.enabled(arena)):
        yield partner


def check_game(game):
    with patch.multiple(switch, PROFILE=PROFILE, draw=draw):
        switch.check_game(game)
