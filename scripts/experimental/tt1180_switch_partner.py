"""Seeded shot changes conditioned on the last flight, scored on native continuations.

Only the far carriage sees the request or the ball state. Enter enabled(arena)
inside the TT994 or TT969 course. Leave the normal TT478 repair context in place.
"""
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

import numpy as np
from scipy.stats import qmc

from . import tt29_partner as plant, tt256_reachable_opponent as reach
from . import tt273_cell_opponent as cells, tt516_practice_plan as plan
from . import tt467_defensive_reply as defense
from .tt29_partner_fast import NetRescuePracticePartner
from .tt253_native_bounce import bounce
from .tt54_opponent_approx import approximate

PROFILE = 'tt1180-reactive-switch-v1'
SEED = 11801212
# Fixed coverage of the paddle's seven search variables. The separate
# per-approach random shift is independent of point length and earlier misses.
SAMPLES = qmc.Sobol(7, seed=SEED).random_base2(8)


def draw(card, leg, previous, ball=None, incoming=None):
    """Draw once at reception. Use only the last observed line and the incoming ball."""
    if not leg:
        return list(plan.M.draw(card, 0))
    rng = np.random.default_rng([int(card['reply_seed']), leg, SEED])
    x, _, z = previous['xyz'] if previous else (0., -1.1, 1.02)
    vx, vy, _ = previous['velocity'] if previous else (0., -3.45, 0.)
    # Weight open space, with down-the-line counters and occasional body shots.
    projected_x = ball[0] + .45*incoming[0]
    bias = np.tanh(5.*x + .75*vx + 1.3*projected_x)
    side = -1 if rng.random() < .50 + .38*bias else 1
    width = rng.uniform(.265, .40) if rng.random() < .72 else rng.uniform(.025, .26)
    # Vary length and pace independently. The arc mix changes after a high
    # ball or a hard return. No discrete family order or fixed alternation.
    fast = rng.random() < .50 + .36*np.tanh(2.3*(3.50+vy) + .15*(incoming[1]-3.))
    pace = rng.uniform(3.92, 4.68) if fast else rng.uniform(2.40, 3.10)
    high = rng.random() < .46 + .34*np.tanh(12.*(1.015-z)) - .08*fast
    height = rng.uniform(1.17, 1.32) if high else rng.uniform(.89, 1.045)
    depth = rng.uniform(1.105, 1.465)
    return [float(side*width), -float(depth), float(height), float(pace)]


def proposals(p, windows, target):
    """Generate variable far impact clocks, face orientations, drives and brush."""
    n = len(windows)
    rows = np.repeat(windows, len(SAMPLES), axis=0)
    req = p.requests[-1]
    rng = np.random.default_rng([int(p.arena.card['reply_seed']), req['leg'], SEED, 1])
    u = (SAMPLES[None, :, :] + rng.uniform(size=(n, 1, 7))) % 1.
    dp, length, loft, bearing, punch, brush, side = u.reshape(-1, 7).T
    xyz, v = rows[:, 1:4], rows[:, 4:7]
    span = xyz[:, 1] - target[1]
    pace = (target[3] + 1.75*(dp-.5)) * np.exp(plant.DRAG*span) / .935
    distance = xyz[:, 1] + .19 + .89*length
    t = np.expm1(plant.DRAG * distance) / (plant.DRAG*pace)
    rate = plant.DRAG*pace
    rise = (plant.TABLE_TOP - xyz[:, 2] + 9.81*t/rate)*rate / -np.expm1(-rate*t) - 9.81/rate
    delta = np.c_[(target[0]-xyz[:, 0])*pace/span, -pace, rise] - v
    size = np.linalg.norm(delta, axis=1)
    axis = delta / size[:, None]
    yaw = np.arctan2(axis[:, 0], -axis[:, 1]) + .19*(bearing-.50)
    pitch = np.arcsin(axis[:, 2]) + .27*(loft-.43)
    normal = np.c_[np.sin(yaw)*np.cos(pitch), -np.cos(yaw)*np.cos(pitch), np.sin(pitch)]
    vertical = np.c_[-np.sin(yaw)*np.sin(pitch), np.cos(yaw)*np.sin(pitch), np.cos(pitch)]
    lateral = np.c_[np.cos(yaw), np.sin(yaw), np.zeros(len(yaw))]
    speed = np.clip(np.sum(v*normal, axis=1) + size/1.82 + 1.24*(punch-.5), -2., 2.94)
    drive = (speed[:, None]*normal + (2.35*brush-.46)[:, None]*vertical
             + (1.4*side-.7)[:, None]*lateral)
    return rows, drive, p.impact.solve(rows, normal, drive)


@lru_cache(maxsize=1)
def regions():
    """Only index existing TT273 patches. The original exact timed tests still apply."""
    keys = sorted(cells.atlas().all)
    lo, hi = zip(*(cells.cell_bounds(k) for k in keys))
    return keys, np.asarray(lo), np.asarray(hi)


def certificate(p, path):
    if len(path) < 2:
        return None
    proof = p.atlas.screen(path)
    if proof is not None:
        return dict(proof, atlas='TT256')
    for sector in ('left', 'right', 'forward_low'):
        proof = cells.stock.atlas().screen(path, sector)
        if proof is not None:
            return dict(proof, atlas='TT261', sector=sector)
    keys, lo, hi = regions()
    xyz = path[:, 1:4]
    valid = np.all((lo <= xyz.max(axis=0)) & (hi >= xyz.min(axis=0)), axis=1)
    for k in np.flatnonzero(valid):
        proof = cells.atlas().screen(path, keys[k])
        if proof is not None:
            return dict(proof, atlas='TT273')
    return None


def choose(p, target, position, velocity, now, short_ball):
    """Compare only strokes with verified approach, bounce and timed support."""
    a = p.arena
    path = p.flight.path(a.ball, a.velocity, a.spin, -1, bounced=a._received_bounce, horizon=.95)
    allowed = ((path[:, 0] >= .12) & (path[:, 2] > (.23 if short_ball else .51))
               & (path[:, 2] < a.table_half_length+.35) & (abs(path[:, 1]) < .81)
               & (path[:, 3] > (.84 if short_ball else .86)) & (path[:, 3] < 1.58))
    options = path[allowed]
    note = dict(windows=len(options), verified=0, qualified_candidates=0)
    if not len(options):
        return None, note
    windows = options[np.linspace(0, len(options)-1, min(len(options), 9)).round().astype(int)]
    rows, drive, (pos, vel, spin, centers, quat) = proposals(p, windows, target)
    scores = approximate(pos, vel, spin, target)
    possible = ((np.linalg.norm(drive, axis=1) <= plant.LINEAR_SPEED)
                & (np.linalg.norm(centers-position, axis=1) <= plant.LINEAR_SPEED*rows[:, 0])
                & (vel[:, 1] < -.5) & np.isfinite(scores))
    ids = np.flatnonzero(possible)
    best = None
    previous = a.crossings.get(p.requests[-1]['leg'])
    last_depth = next((-e['ball'][1] for e in reversed(a.events)
                       if e['kind'] == 'legal_return' and e['side'] == -1), None)
    trajectory = plant._short_trajectory if short_ball else plant._trajectory
    for i in ids[np.argsort(scores[ids], kind='stable')[:300]]:
        if note['verified'] >= 32:
            break
        stroke = trajectory(now, rows[i, 0], position, velocity, centers[i], drive[i], quat[i], target)
        if stroke is None or not plant._clears_table(stroke, a.table_half_length, a.table_half_width):
            continue
        if min(stroke.center[1], stroke.center[1] + .083*stroke.velocity[1]) < .10:
            continue
        note['verified'] += 1
        start = np.searchsorted(path[:, 0], stroke.eta-.035)
        departure = p.impact.verify_approach(path[start], stroke)
        if departure is None:
            continue
        flight = p.flight._window(*departure, -1, False, .98, min_y=-1.86)
        proof = certificate(p, flight)
        if proof is None:
            continue
        hit = bounce(p.flight, departure, half_width=a.table_half_width, half_length=a.table_half_length)
        if hit is None:
            continue
        note['qualified_candidates'] += 1
        # Score the actual predicted flight at the requested depth. The
        # certified patch can be elsewhere along this same legal trajectory.
        r = flight[np.argmin(abs(flight[:, 2]-target[1]))]
        score = abs(r[1:4]-target[:3]) @ [5., 4., 8.] + .88*abs(-r[5]-target[3])
        # Reward changes in placement and length without an abrupt cutoff.
        if last_depth is not None:
            score -= .87*abs(-hit[1]-last_depth)
        if previous:
            x, _, z = previous['xyz']
            vx, vy, _ = previous['velocity']
            score -= (.95*abs(r[1]-x) + 1.8*abs(r[3]-z) + .30*abs(r[5]-vy) + .22*abs(r[4]-vx))
        if best is None or score < best[0]:
            best = score, stroke, dict(eta_s=float(stroke.eta), strike_xyz=rows[i, 1:4].tolist(),
                blade_velocity=stroke.velocity.tolist(), expected_receive=r[1:7].tolist(),
                predicted_departure=departure[1].tolist(), predicted_departure_spin=departure[2].tolist(),
                reach_certificate=dict(proof, predicted_bounce=hit.tolist()))
    if best is None:
        return None, note
    return best[1], dict(note, **best[2])


class Partner(reach.ReachablePartner):
    def advance(self):
        a = self.arena
        if a.card is not None and a._last_hitter == 1 and a.velocity[1] > .32 and self.reception != a.contacts:
            leg = len(self.requests)
            if not leg:
                # Identical target, planner, repair and motor as the TT817 opening.
                return super().advance()
            target = draw(a.card, leg, a.crossings.get(leg), a.ball, a.velocity)
            self.targets = np.array([target])
            self.requests.append(dict(leg=leg, target=target, draw=PROFILE, reception=int(a.contacts),
                time_s=float(a.data.time), observed_ball=a.ball.tolist(), observed_incoming=a.velocity.tolist(),
                observed_spin=a.spin.tolist(), carriage=a.data.qpos[self.qpos:self.qpos+7].tolist(),
                selected_index=None, selected_sector=None, selected_target=None, commit_time_s=None))
        before = len(self.reports)
        self._refresh_bounce()
        NetRescuePracticePartner.advance(self)
        if len(self.requests) < 2:
            return
        req = self.requests[-1]
        # An unanswered arriving ball may still be playable from the now
        # attained carriage state. One last native search after TT478 failed.
        if (self.stroke is None and req['selected_index'] is None and len(self.reports) > before
                and self.reports[-1]['stage'] in (2, 3, 'net_same_aim') and not req.get('defense')
                and a._last_hitter == 1 and a.velocity[1] > .32 and self.reception == a.contacts):
            req['defense'] = defense.choose(self)
        if self.stroke is not None and req['selected_index'] is None:
            req.update(selected_index=2, selected_sector='repair', selected_target=self.target.tolist(),
                       commit_time_s=float(a.data.time))

    def _plan(self, target, position, velocity, now, *, short_ball=False):
        req = self.requests[-1]
        if not req['leg']:
            return super()._plan(target, position, velocity, now, short_ball=short_ball)
        rank = req['selected_index']
        if rank in (None, 0):
            stroke, report = choose(self, target, position, velocity, now, short_ball)
            if stroke is not None:
                req.update(selected_index=0, selected_sector='switch', selected_target=target.tolist(),
                           commit_time_s=now, preview=report)
                return stroke, report
            if rank == 0 or not report['windows']:
                return None, report
        # No compatible candidate. Keep the incumbent stock law as rescue.
        fallback = np.asarray(plan.M.draw(self.arena.card, req['leg'])) if rank is None else target
        stroke, note = super()._plan(fallback, position, velocity, now, short_ball=short_ball)
        if stroke is not None:
            self.target = fallback
            req.update(selected_index=1, selected_sector='core', selected_target=fallback.tolist(),
                       commit_time_s=now, preview=note)
        return stroke, note


@contextmanager
def enabled(arena):
    partner = Partner(arena, atlas=reach.load_atlas())

    def current_draw(card, leg):
        if not leg:
            return draw(card, 0, None)
        req = partner.requests[leg]
        return draw(card, leg, arena.crossings.get(leg), req['observed_ball'], req['observed_incoming'])

    with (patch.object(arena, 'partner', partner), patch.object(plan, 'DRAW', current_draw),
          patch.object(reach, 'draw', current_draw)):
        yield partner


def check_game(game):
    """Regenerate every lottery from its own preceding physical observations."""
    for point in game['points']:
        placements = point['placements']
        delivered = placements['delivered']
        for leg, req in enumerate(placements['requested']):
            line = delivered[leg-1]['receive_line'] if leg else None
            target = draw(point['card'], leg, line, req['observed_ball'], req['observed_incoming'])
            if req['leg'] != leg or target != req['target']:
                raise ValueError('The far request changed')
            if not leg:
                continue
            if req['draw'] != PROFILE:
                raise ValueError('Incorrect reply law')
            if leg < len(delivered):
                if req['commit_time_s'] is None or req['commit_time_s'] >= delivered[leg]['far_contact']['time']:
                    raise ValueError('No recorded pre-contact physical commitment')
                if req['selected_index'] not in (0, 1, 2):
                    raise ValueError('Unknown partner selection')
