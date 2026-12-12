"""Opt-in signed brush directions on the TT1180 physical partner."""
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import tt1225_height_wings as search

switch, plant = search.switch, search.plant
SEED = 13401212
PROFILE = 'tt1340-signed-brush-v1'
DIRECTIONS = ('top', 'back', 'side+', 'side-')


def unit(x):
    return x / np.maximum(1e-9, np.linalg.norm(x, axis=1, keepdims=True))


def projected(velocity, spin, request):
    """Signed departure component using TT1315's outgoing horizontal frame."""
    if request.startswith('side'):
        return spin[..., 2] if request == 'side+' else -spin[..., 2]
    z = (velocity[..., 0]*spin[..., 1]-velocity[..., 1]*spin[..., 0])
    z /= np.linalg.norm(velocity[..., :2], axis=-1)
    return z if request == 'top' else -z


def proposals(p, windows, target, request):
    """Tilt the face into the brush and spend part of the remaining speed on shear."""
    # Reuse the ordinary proposal geometry. Defer its isolated impact solve
    # until the face normal and physical blade velocity have been chosen.
    passthrough = SimpleNamespace(solve=lambda rows, normal, drive: normal)
    ordinary = SimpleNamespace(arena=p.arena, requests=p.requests, impact=passthrough)
    rows, drive, normal = switch.proposals(ordinary, windows, target)
    speed = (drive * normal).sum(axis=1, keepdims=True)
    rng = np.random.default_rng([int(p.arena.card['reply_seed']), p.requests[-1]['leg'], SEED])
    u = rng.random((3, len(rows), 1))
    if request in ('top', 'back'):
        axis = np.array([1., 0., 0.]) if request == 'top' else np.array([-1., 0., 0.])
    else:
        axis = np.array([0., 0., 1.]) if request == 'side+' else np.array([0., 0., -1.])
    direction = unit(np.cross(normal, axis))
    normal = unit(normal - (.01 + .12*u[0])*direction)
    shear = unit(np.cross(normal, axis))
    tangent = unit(shear + .95*(u[1]-.5)*np.cross(normal, shear))
    headroom = np.sqrt((.935*plant.LINEAR_SPEED)**2-speed**2)
    drive = speed*normal + headroom*(.45+.55*np.sqrt(u[2]))*tangent
    return rows, drive, p.impact.solve(rows, normal, drive)


def choose(p, target, position, velocity, now, short_ball, *, request=None):
    a = p.arena
    leg = p.requests[-1]['leg']
    if request is None:
        rng = np.random.default_rng([int(a.card['reply_seed']), leg, SEED, 1])
        request = DIRECTIONS[int(rng.integers(4))]
    p.requests[-1]['brush'] = request
    path = p.flight.path(a.ball, a.velocity, a.spin, -1, bounced=a._received_bounce, horizon=1.16)
    allowed = ((path[:, 0] >= .12) & (path[:, 2] > (.23 if short_ball else .51))
               & (path[:, 2] < a.table_half_length+.51) & (abs(path[:, 1]) < .81)
               & (path[:, 3] > (.84 if short_ball else .86)) & (path[:, 3] < 1.58))
    options = path[allowed]
    note = dict(windows=len(options), brush=request, verified=0, qualified_candidates=0)
    if not len(options):
        return None, note
    windows = options[np.linspace(0, len(options)-1, 14).round().astype(int)]
    rows, drive, (pos, vel, spin, centers, quat) = proposals(p, windows, target, request)
    scores = search.rank(pos, vel, spin, target) - .125*projected(vel, spin, request)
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
        proof = switch.certificate(p, flight)
        if proof is None:
            continue
        hit = switch.bounce(p.flight, departure, half_width=a.table_half_width, half_length=a.table_half_length)
        if hit is None:
            continue
        note['qualified_candidates'] += 1
        r = flight[np.argmin(abs(flight[:, 2]-target[1]))]
        desired = float(projected(departure[1], departure[2], request))
        loss = abs(r[1:4]-target[:3]) @ [40., 18., 32.] + 5.*abs(-r[5]-target[3]) - desired
        if best is None or loss < best[0]:
            best = loss, stroke, dict(eta_s=float(stroke.eta), strike_xyz=rows[i, 1:4].tolist(),
                blade_velocity=stroke.velocity.tolist(), expected_receive=r[1:7].tolist(),
                predicted_departure=departure[1].tolist(), predicted_departure_spin=departure[2].tolist(),
                reach_certificate=dict(proof, predicted_bounce=hit.tolist()), signed_component=desired)
    if best is None:
        stroke, fallback = search.base_search(p, target, position, velocity, now, short_ball)
        return stroke, dict(fallback, brush_attempt=note)
    return best[1], dict(note, **best[2])


@contextmanager
def enabled(arena, request=None):
    if request is not None and request not in DIRECTIONS:
        raise ValueError('Expected signed spin direction')
    with (patch.multiple(switch, PROFILE=PROFILE, choose=partial(choose, request=request)),
          switch.enabled(arena) as partner, search.guard.enabled(arena)):
        yield partner


def check_game(game):
    with patch.object(switch, 'PROFILE', PROFILE):
        switch.check_game(game)
