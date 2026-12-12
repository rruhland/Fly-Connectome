"""TT1180 with targeted high arcs and outer wings through timed blade patches."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from . import tt1180_switch_partner as switch, tt1220_clamp_guard as guard

PROFILE = 'tt1225-height-wings-v1'
SEED = 12251212
HEIGHT, WIDTH = 1.25, .40
base_draw, base_search = switch.draw, switch.choose
plant = switch.plant


def draw(card, leg, previous, ball=None, incoming=None, *, request=None):
    """Optional explicit high, left, right or wing request for mixed courses."""
    goal = base_draw(card, leg, previous, ball, incoming)
    if not leg:
        return goal
    rng = np.random.default_rng([int(card['reply_seed']), leg, SEED])
    z = previous['xyz'][2] if previous else 1.025
    high = .34 + .16*np.tanh(10.*(1.055-z))
    u = rng.random()
    side = 1 if goal[0] > 0 else -1
    if request is None:
        request = 'high' if u < high else 'wing' if u < high + .38 else 'regular'
    if request in ('left', 'right'):
        side = -1 if request == 'left' else 1
    if request == 'high':
        return [side*rng.uniform(.025, .135), -rng.uniform(1.265, 1.345),
                rng.uniform(1.315, 1.36), rng.uniform(2.35, 2.93)]
    if request in ('left', 'right', 'wing'):
        return [side*rng.uniform(.405, .415), -rng.uniform(1.320, 1.365),
                rng.uniform(1.04, 1.10) if side < 0 else rng.uniform(.985, 1.025),
                rng.uniform(2.95, 4.15)]
    if request != 'regular':
        raise ValueError('Unknown shot request')
    return goal


def kind(target):
    if target[2] >= HEIGHT:
        return 'high'
    if abs(target[0]) >= WIDTH:
        return 'right' if target[0] > 0 else 'left'
    return 'regular'


def rank(pos, vel, spin, goal):
    """Coarse flight screen only. The TT54 z ceiling excluded tall post-bounce arcs."""
    dt = .014
    xyz, v, w = (x.copy() for x in (pos, vel, spin))
    n = len(xyz)
    net = np.zeros(n, bool)
    bounced = np.zeros(n, bool)
    scores = np.full(n, np.inf)
    high = kind(goal) == 'high'
    for _ in range(70):
        a = -plant.DRAG*np.linalg.norm(v, axis=1, keepdims=True)*v + plant.LIFT*np.cross(w, v)
        a[:, 2] -= 9.81
        p = xyz + dt*(v + .5*dt*a)
        v += dt*a
        net |= (xyz[:, 1] >= 0.) & (p[:, 1] < 0.) & (p[:, 2] > plant.NET_TOP)
        first = ((xyz[:, 2] >= plant.TABLE_TOP) & (p[:, 2] < plant.TABLE_TOP)
                 & (p[:, 1] < -.10) & (p[:, 1] > -1.35) & ~bounced)
        bounced |= first
        if np.any(first):
            p[first, 2] = 2*plant.TABLE_TOP-p[first, 2]
            slip = v[first, :2] - plant.BALL_RADIUS*w[first][:, [1, 0]]*[1., -1.]
            impulse = np.minimum(.24, -.335*v[first, 2]/np.maximum(.01, np.linalg.norm(slip, axis=1)))
            v[first, :2] -= impulse[:, None]*slip
            v[first, 2] *= -.88
        index = net & bounced & (xyz[:, 1] > goal[1]) & (p[:, 1] <= goal[1]) & (p[:, 2] > .85)
        if np.any(index):
            scores[index] = (abs(p[index, 0]-goal[0])*(3. if high else 19.)
                             + abs(p[index, 2]-goal[2])*(12. if high else 5.)
                             + .36*abs(v[index, 1]+goal[3]))
        xyz = p
        w *= 1. - .18*dt
    return scores


def special(path, group):
    """Find an actual timed witness for the requested height or wing."""
    if len(path) < 2:
        return None
    if group == 'high':
        if path[:, 3].max() < HEIGHT:
            return None
    else:
        sign = 1 if group == 'right' else -1
        if np.max(sign*path[:, 1]) < WIDTH:
            return None
        atlas = switch.cells.stock.atlas()
        for i in range(len(atlas.sectors[group][0])):
            proof = atlas.screen(path, group, witness_index=i)
            if proof and sign*proof['state'][1] >= WIDTH:
                return dict(proof, atlas='TT261', sector=group)
    keys, lo, hi = switch.regions()
    xyz = path[:, 1:4]
    valid = np.all((lo <= xyz.max(axis=0)) & (hi >= xyz.min(axis=0)), axis=1)
    if group == 'high':
        valid &= lo[:, 2] >= HEIGHT
    elif group == 'left':
        valid &= hi[:, 0] <= -WIDTH
    else:
        valid &= lo[:, 0] >= WIDTH
    for i in np.flatnonzero(valid):
        proof = switch.cells.atlas().screen(path, keys[i])
        if proof is not None:
            return dict(proof, atlas='TT273')
    return None


def choose(p, target, position, velocity, now, short_ball):
    group = kind(target)
    if group == 'regular':
        return base_search(p, target, position, velocity, now, short_ball)
    a = p.arena
    path = p.flight.path(a.ball, a.velocity, a.spin, -1, bounced=a._received_bounce, horizon=1.16)
    mask = ((path[:, 0] >= .12) & (path[:, 2] > (.23 if short_ball else .51))
            & (path[:, 2] < a.table_half_length+.51) & (abs(path[:, 1]) < .81)
            & (path[:, 3] > (.84 if short_ball else .86)) & (path[:, 3] < 1.58))
    options = path[mask]
    note = dict(windows=len(options), group=group, verified=0, qualified_candidates=0, extreme_candidates=0)
    if not len(options):
        return None, note
    windows = options[np.linspace(0, len(options)-1, 16).round().astype(int)]
    rows, drive, (pos, vel, spin, centers, quat) = switch.proposals(p, windows, target)
    scores = rank(pos, vel, spin, target)
    if group == 'high':
        scores -= 5.*rows[:, 3]
    possible = ((np.linalg.norm(drive, axis=1) <= plant.LINEAR_SPEED)
                & (np.linalg.norm(centers-position, axis=1) <= plant.LINEAR_SPEED*rows[:, 0])
                & (vel[:, 1] < -.5) & np.isfinite(scores))
    ids = np.flatnonzero(possible)
    trajectory = plant._short_trajectory if short_ball else plant._trajectory
    best = None
    for i in ids[np.argsort(scores[ids], kind='stable')[:600]]:
        if note['verified'] >= 90 or note['extreme_candidates'] >= 4:
            break
        stroke = trajectory(now, rows[i, 0], position, velocity, centers[i], drive[i], quat[i], target)
        if stroke is None or not plant._clears_table(stroke, a.table_half_length, a.table_half_width):
            continue
        if min(stroke.center[1], stroke.center[1]+.083*stroke.velocity[1]) < .10:
            continue
        note['verified'] += 1
        start = np.searchsorted(path[:, 0], stroke.eta-.035)
        departure = p.impact.verify_approach(path[start], stroke)
        if departure is None:
            continue
        flight = p.flight._window(*departure, -1, False, .98, min_y=-1.86)
        proof = special(flight, group)
        extreme = proof is not None
        if proof is None:
            proof = switch.certificate(p, flight)
        if proof is None:
            continue
        hit = switch.bounce(p.flight, departure, half_width=a.table_half_width, half_length=a.table_half_length)
        if hit is None:
            continue
        note['qualified_candidates'] += 1
        note['extreme_candidates'] += int(extreme)
        r = flight[np.argmin(abs(flight[:, 2]-target[1]))]
        distance = abs(r[1:4]-target[:3]) @ [7., 5., 11.] + .38*abs(-r[5]-target[3])
        key = (not extreme, float(distance))
        if best is None or key < best[0]:
            best = key, stroke, dict(eta_s=float(stroke.eta), strike_xyz=rows[i, 1:4].tolist(),
                blade_velocity=stroke.velocity.tolist(), expected_receive=r[1:7].tolist(),
                predicted_departure=departure[1].tolist(), predicted_departure_spin=departure[2].tolist(),
                reach_certificate=dict(proof, predicted_bounce=hit.tolist()), extreme=extreme)
    if best is not None:
        return best[1], dict(note, **best[2])
    stroke, fallback = base_search(p, target, position, velocity, now, short_ball)
    return stroke, dict(fallback, first_search=note, extreme=False)


@contextmanager
def enabled(arena):
    with (patch.multiple(switch, PROFILE=PROFILE, draw=draw, choose=choose),
          switch.enabled(arena) as partner, guard.enabled(arena)):
        yield partner


def check_game(game):
    with patch.multiple(switch, PROFILE=PROFILE, draw=draw):
        switch.check_game(game)
