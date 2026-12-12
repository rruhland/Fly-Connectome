"""Opt-in rising-ball partner for a faster variant of TT1180."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from . import tt1180_switch_partner as switch

PROFILE = 'tt1182-rising-ball-v1'
SEED = 11821212
base_draw, base_search = switch.draw, switch.choose
base_proposals = switch.proposals


def draw(card, leg, previous, ball=None, incoming=None):
    """Retain the lateral counter, with more drives and an occasional slower arc."""
    goal = base_draw(card, leg, previous, ball, incoming)
    if not leg:
        return goal
    rng = np.random.default_rng([card['reply_seed'], leg, SEED])
    pace = -previous['velocity'][1] if previous else 3.45
    if rng.random() < .18 + .35*np.tanh(max(0., pace-3.80)*2.):
        goal[3] = float(rng.uniform(2.65, 3.20))
        goal[2] = float(rng.uniform(1.18, 1.325))
    else:
        goal[3] = float(rng.uniform(4.05, 4.77))
        goal[2] = float(rng.uniform(.89, 1.045))
    return goal


def choose(p, target, position, velocity, now, short_ball):
    """Prefer earlier interceptions and a shorter approach after the near bounce.

    If no such shot has a verified drive, bounce and timed witness, retain
    the unrestricted TT1180 search with the same request before stock rescue.
    """
    card, leg = p.arena.card, p.requests[-1]['leg']
    rng = np.random.default_rng([card['reply_seed'], leg, SEED, 1])
    # Give high counters access to all strike times. Forcing the very first
    # rising contact on those requests tends to turn them into soft low balls.
    if target[3] <= 4.:
        stroke, note = base_search(p, target, position, velocity, now, short_ball)
        note.update(early=False, early_checks=0, change_of_pace=True)
        return stroke, note
    span = float(rng.uniform(.055, .12))
    min_depth = float(rng.uniform(.59, .81))

    def earlier(partner, windows, goal):
        prefix = windows[windows[:, 0] <= windows[0, 0]+span]
        # More samples at distinct face orientations on each of the few
        # remaining post-bounce clocks. No change in the motor limits.
        samples = np.linspace(0, len(prefix)-1, 9).round().astype(int)
        return base_proposals(partner, prefix[samples], goal)

    native = switch.bounce

    def deeper(*args, **kwargs):
        result = native(*args, **kwargs)
        return result if result is not None and result[1] <= -min_depth else None

    args = p, target, position, velocity, now, short_ball
    with patch.object(switch, 'proposals', earlier), patch.object(switch, 'bounce', deeper):
        stroke, note = base_search(*args)
    early = stroke is not None
    checked = note['verified']
    if not early and note['windows']:
        stroke, note = base_search(*args)
    note.update(early=early, early_span_s=span, early_min_depth_m=min_depth, early_checks=checked)
    return stroke, note


@contextmanager
def enabled(arena):
    with (patch.multiple(switch, PROFILE=PROFILE, draw=draw, choose=choose),
          switch.enabled(arena) as partner):
        yield partner


def check_game(game):
    with patch.multiple(switch, PROFILE=PROFILE, draw=draw):
        switch.check_game(game)
