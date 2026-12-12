"""Prefer an unpredictable change from the previous physical racket and table spin."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from . import tt1355_mixed_spin as prior, tt1315_spin_audit as audit

B, C = prior.B, prior.C
S, plant = C.S, B.plant
SEED = 13651212
PROFILE = 'tt1365-reactive-spin-v1'


def observed(events, stamp):
    """Only the opponent's preceding shot in this point, observed before planning."""
    far = next(e for e in reversed(events) if e['time'] <= stamp and e['kind'] == 'separation'
               and e.get('collider') == 'rival_racket')
    table = next(e for e in events if far['time'] < e['time'] <= stamp and
                 e['kind'] == 'separation' and e.get('collider') == 'table')
    return [(audit.frame(e['velocity']) @ e['spin']).tolist() for e in (far, table)]


def direction(card, leg, target, history):
    """Leave occasional repeats and preserve most of the rare high placements."""
    keep, axis, sign = np.random.default_rng([int(card['reply_seed']), leg, SEED]).random(3)
    if keep < (.66 if target[2] >= 1.25 else .16):
        return None
    far, table = history
    side = (far[2]+table[2])*.5
    if axis < .53 + .22*np.tanh(abs(side)/16.):
        return 'side+' if sign < .5-.44*np.tanh(side/7.) else 'side-'
    vertical = .6*far[0]+.4*table[0]
    return 'back' if sign < .60+.31*np.tanh(vertical/15.) else 'top'


def evaluate(p, target, req, departure, flight, depth):
    """Compare verified drives on placement, speed and signed changes at both ends."""
    # The guarded path and native first bounce have already passed. The
    # opposite-side arrival solver also exposes spin just after the bounce.
    after = p.flight.path(*departure, 1, bounced=False, horizon=.98)
    if not len(after):
        return None
    table = after[0]
    far = audit.frame(departure[1]) @ departure[2]
    post = audit.frame(table[4:7]) @ table[7:10]
    brush = req['brush']
    component = float(B.projected(departure[1], departure[2], brush))
    post_component = float(B.projected(table[4:7], table[7:10], brush))
    delta = np.abs((np.array([far, post])-req['spin_reading'])[:, [0, 2]])
    r = flight[np.argmin(abs(flight[:, 2]-target[1]))]
    loss = abs(r[1:4]-target[:3]) @ [56., 24., 46.] + 7.*abs(-r[5]-target[3])
    loss -= .49*component + .60*post_component + .14*np.sum(delta)
    previous = p.arena.crossings.get(req['leg'])
    if previous:
        line = flight[np.argmin(abs(flight[:, 2]+1.10))]
        x, _, z = previous['xyz']
        vx, vy, _ = previous['velocity']
        loss -= (7.*abs(line[1]-x) + 14.*abs(line[3]-z) + 3.*abs(line[5]-vy)
                 + 2.*abs(line[4]-vx))
    if depth is not None:
        loss -= 6.*abs(after[0, 2]-depth)
    return float(loss), dict(expected_receive=r[1:7].tolist(), signed_component=component,
        post_component=post_component, predicted_post_spin=post.tolist())


def choose(p, target, position, velocity, now, short_ball):
    a = p.arena
    req = p.requests[-1]
    args = p, target, position, velocity, now, short_ball
    if 'spin_reading' not in req:
        req['spin_reading'] = observed(a.events, req['time_s'])
    brush = direction(a.card, req['leg'], req['target'], req['spin_reading'])
    if brush is None:
        return C.choose(*args)
    req['brush'] = brush
    depth = next((e['ball'][1] for e in reversed(a.events)
                  if e['kind'] == 'legal_return' and e['side'] == -1), None)
    path = p.flight.path(a.ball, a.velocity, a.spin, -1, bounced=a._received_bounce, horizon=1.16)
    allowed = ((path[:, 0] >= .12) & (path[:, 2] > (.23 if short_ball else .51))
               & (path[:, 2] < a.table_half_length+.51) & (abs(path[:, 1]) < .81)
               & (path[:, 3] > (.84 if short_ball else .86)) & (path[:, 3] < 1.58))
    options = path[allowed]
    note = dict(windows=len(options), brush=brush, verified=0, qualified_candidates=0)
    if not len(options):
        return None, note
    windows = options[np.linspace(0, len(options)-1, 14).round().astype(int)]
    rows, drive, (pos, vel, spin, centers, quat) = B.proposals(p, windows, target, brush)
    scores = B.search.rank(pos, vel, spin, target) - .14*B.projected(vel, spin, brush)
    possible = ((np.linalg.norm(drive, axis=1) <= plant.LINEAR_SPEED)
                & (np.linalg.norm(centers-position, axis=1) <= plant.LINEAR_SPEED*rows[:, 0])
                & (vel[:, 1] < -.5) & np.isfinite(scores))
    indices = np.flatnonzero(possible)
    trajectory = plant._short_trajectory if short_ball else plant._trajectory
    best = None
    for i in indices[np.argsort(scores[indices], kind='stable')[:480]]:
        if note['verified'] >= 52:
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
        proof = S.certificate(p, flight)
        if proof is None:
            continue
        hit = S.bounce(p.flight, departure, half_width=a.table_half_width, half_length=a.table_half_length)
        if hit is None:
            continue
        assessed = evaluate(p, target, req, departure, flight, depth)
        if assessed is None:
            continue
        loss, forecast = assessed
        note['qualified_candidates'] += 1
        if best is None or loss < best[0]:
            best = loss, stroke, dict(eta_s=float(stroke.eta), strike_xyz=rows[i, 1:4].tolist(),
                blade_velocity=stroke.velocity.tolist(), **forecast,
                predicted_departure=departure[1].tolist(), predicted_departure_spin=departure[2].tolist(),
                reach_certificate=dict(proof, predicted_bounce=hit.tolist()))
    if best is None:
        stroke, fallback = B.search.base_search(*args)
        return stroke, dict(fallback, brush_attempt=note)
    return best[1], dict(note, **best[2])


@contextmanager
def enabled(arena):
    with (patch.multiple(S, PROFILE=PROFILE, draw=C.draw, choose=choose),
          S.enabled(arena) as partner, B.search.guard.enabled(arena)):
        yield partner


def check_game(game):
    with patch.multiple(S, PROFILE=PROFILE, draw=C.draw):
        S.check_game(game)
    for point in game['points']:
        placements = point['placements']
        for req in placements['requested'][1:]:
            if 'spin_reading' not in req and req['leg'] >= len(placements['delivered']):
                continue
            history = observed(point['events'], req['time_s'])
            assert req['spin_reading'] == history
            assert req.get('brush') == direction(point['card'], req['leg'], req['target'], history)
