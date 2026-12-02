"""New bounce-targeted opponent. The historical TT37 profiles are unchanged."""

from itertools import product

import numpy as np

from .tt4_arena import (BALL_RADIUS, SPIN_DECAY,
                        TABLE_HALF_LENGTH, TABLE_HALF_WIDTH, TABLE_HEIGHT, mujoco)
from .tt29_partner import (_air, _clears_table, _short_trajectory, _trajectory,
                           ANGULAR_SPEED, LINEAR_SPEED, LINEAR_ACCELERATION, MASS)
from .tt29_partner_fast import NetRescuePracticePartner
from .tt29_rally_physics import DRAG, LIFT, NET_TOP, TABLE_TOP
from .tt31_curriculum_opponent import FIXED
from .tt37_opponent import LiveArena, MAX_CONTROL_STEPS


PROFILE = 'tt243-full-bounce-v1'
FIELDS = ('bounce_x_m', 'bounce_y_m', 'preferred_departure_y_mps', 'preferred_brush_mps')
# Exact playing surface, not the earlier receiver-line window. The continuous
# draws make endpoints measure zero. No clip or resample when infeasible.
BOUNDS = ((-TABLE_HALF_WIDTH, TABLE_HALF_WIDTH), (-TABLE_HALF_LENGTH, 0.), (3.1, 5.), (0., 1.15))
DEPTH_EDGES = np.linspace(-TABLE_HALF_LENGTH, 0., 6)
WIDTH_EDGES = np.linspace(-TABLE_HALF_WIDTH, TABLE_HALF_WIDTH, 8)
WITHIN_M = .10


def draw(card, leg):
    seed = ([int(card['seed']), 243013] if leg == 0
            else [int(card['reply_seed']), int(leg), 243031])
    lo, hi = np.array(BOUNDS).T
    return np.random.default_rng(seed).uniform(lo, hi)


def _rank(out, target, *, half_width, half_length):
    """Cheap integrated flight, used for ranking only. The ref sees no result from here."""
    p, v, w = [a.copy() for a in out]
    dt = .008
    n = len(v)
    active = np.ones(n, dtype=bool)
    crossing = np.full(n, -1.)
    landing = np.full((n, 2), np.inf)
    for _ in range(114):
        a = -DRAG * np.linalg.norm(v, axis=1, keepdims=True) * v + LIFT * np.cross(w, v)
        a[:, 2] -= 9.81
        next_p = p + dt * (v + .5 * dt * a)
        at_net = active & (p[:, 1] >= 0.) & (next_p[:, 1] < 0.)
        t = p[at_net, 1] / (p[at_net, 1] - next_p[at_net, 1])
        crossing[at_net] = p[at_net, 2] + t * (next_p[at_net, 2] - p[at_net, 2])
        down = active & (p[:, 2] > TABLE_TOP) & (next_p[:, 2] <= TABLE_TOP)
        t = (p[down, 2] - TABLE_TOP) / (p[down, 2] - next_p[down, 2])
        landing[down] = p[down, :2] + t[:, None] * (next_p[down, :2] - p[down, :2])
        active &= ~down & (next_p[:, 1] > -half_length - .20)
        if not active.any():
            break
        p = next_p
        v += dt * a
        w *= 1. - SPIN_DECAY * dt
    offset = np.linalg.norm(landing - target[:2], axis=1)
    legal = ((crossing >= NET_TOP - .025) & (landing[:, 1] <= .015)
             & (landing[:, 1] >= -half_length - .035) & (abs(landing[:, 0]) <= half_width + .035))
    weak_clearance = .45 * np.maximum(0., NET_TOP + .021 - crossing)
    offset += weak_clearance + .009 * np.abs(out[1][:, 1] + target[2])
    return np.where(legal, offset, np.inf)


def native_bounce(flight, departure, *, half_width, half_length):
    """Continue the isolated real solver until its first native surface or net contact."""
    model, data = flight.model, flight.data
    mujoco.mj_resetData(model, data)
    p, v, w = departure
    data.qpos[:3], data.qvel[:3], data.qvel[3:] = p, v, w
    mujoco.mj_forward(model, data)
    spin = np.empty(3)
    for _ in range(round(1.05 / flight.dt)):
        mujoco.mju_rotVecQuat(spin, data.qvel[3:], data.qpos[3:7])
        _air(data.xfrc_applied[1], data.qvel[:3], spin)
        mujoco.mj_step(model, data)
        for c in data.contact:
            if c.efc_address < 0:
                continue
            if flight.net in c.geom:
                return None  # The planner prefers clear net crossings. Live referee remains unchanged.
            if int(c.geom[0]) not in flight.surface and int(c.geom[1]) not in flight.surface:
                continue
            x, y, z = c.pos
            if abs(c.frame[2]) < .55 or z < TABLE_HEIGHT - .035:
                return None
            if -half_length - 1e-7 <= y < 0. and abs(x) <= half_width + 1e-7:
                return c.pos.copy()
            return None
        if data.qpos[1] < -half_length - BALL_RADIUS or data.qpos[2] < TABLE_HEIGHT - .04:
            break
    return None


# Candidate counts and limits are fixed across destinations. No changing arm physics.
COARSE = np.asarray(list(product((2.0, 2.75, 3.5, 4.35, 5.25, 6.25),
                                  (-.05, .035, .12, .225),
                                  (-.058, 0., .058), (-.32, .20, .65), (.0, .85))))
REFINE = np.asarray(list(product((-.28, 0., .28), (-.044, 0., .044),
                                  (-.034, 0., .034), (-.28, 0., .28), (0.,))))


class FullTablePartner(NetRescuePracticePartner):
    def reset(self, **settings):
        super().reset(**settings)
        self.requests = []
        self.checked_bounce = None

    def _variants(self, rows, settings, target):
        p, v = rows[:, 1:4], rows[:, 4:7]
        pace, loft, bearing, normal_drive, brush_adjust = settings.T
        depth = p[:, 1] - target[1]
        time = np.expm1(DRAG * depth) / (DRAG * pace)
        decay = DRAG * pace
        integrated_decay = -np.expm1(-decay * time)
        z = (TABLE_TOP - p[:, 2] + 9.81 * time / decay) * decay / integrated_decay - 9.81 / decay
        desired = np.c_[(target[0] - p[:, 0]) * pace / depth, -pace, z]
        delta = desired - v
        unit = delta / np.linalg.norm(delta, axis=1, keepdims=True)
        yaw = np.arctan2(unit[:, 0], -unit[:, 1]) + bearing
        pitch = np.arcsin(unit[:, 2]) + loft
        normal = np.c_[np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)]
        normal_speed = np.clip((v * normal).sum(axis=1) + np.linalg.norm(delta, axis=1) / 1.82
                               + normal_drive, -1.85, 2.76)
        tangent = np.c_[-np.sin(yaw) * np.sin(pitch), np.cos(yaw) * np.sin(pitch), np.cos(pitch)]
        drive = normal_speed[:, None] * normal + (target[3] + brush_adjust)[:, None] * tangent
        p, v, w, centers, quats = self.impact.solve(rows, normal, drive)
        score = _rank((p, v, w), target, half_width=self.arena.table_half_width,
                      half_length=self.arena.table_half_length)
        score[np.linalg.norm(drive, axis=1) > LINEAR_SPEED] = np.inf
        return score, drive, centers, quats, p, v, w

    def _plan(self, target, position, velocity, now, *, short_ball=False):
        a = self.arena
        path = self.flight.path(a.ball, a.velocity, a.spin, -1, bounced=a._received_bounce, horizon=.95)
        near_depth = .23 if short_ball else .45
        usable = ((path[:, 0] >= .12) & (path[:, 2] > near_depth) & (path[:, 2] < a.table_half_length + .35)
                  & (abs(path[:, 1]) < .81) & (path[:, 3] > .856) & (path[:, 3] < 1.58))
        options = path[usable]
        note = dict(target=target.tolist(), windows=len(options), tested=0, verified=0)
        if not len(options):
            return None, note
        trajectory = _short_trajectory if short_ball else _trajectory
        take = np.unique(np.linspace(0, len(options) - 1, min(8, len(options))).round().astype(int))
        coarse_rows = np.repeat(options[take], len(COARSE), axis=0)
        coarse_settings = np.tile(COARSE, (len(take), 1))
        coarse = self._variants(coarse_rows, coarse_settings, target)
        selected = []

        def ranked(rows, batch, maximum):
            scores, drive, centers, quats, *departures = batch
            native = 0
            for j in np.argsort(scores, kind='stable'):
                if not np.isfinite(scores[j]) or native >= maximum:
                    break
                if (np.linalg.norm(centers[j] - position) > LINEAR_SPEED * rows[j, 0]
                        or rows[j, 0] < .12):
                    continue
                stroke = trajectory(now, rows[j, 0], position, velocity, centers[j], drive[j], quats[j], target)
                if stroke is None or not _clears_table(stroke, a.table_half_length, a.table_half_width):
                    continue
                if min(stroke.center[1], stroke.center[1] + .083 * stroke.velocity[1]) < .10:
                    continue
                native += 1
                result = native_bounce(self.flight, [p[j] for p in departures], half_width=a.table_half_width,
                                       half_length=a.table_half_length)
                if result is None:
                    continue
                loss = np.linalg.norm(result[:2] - target[:2]) + .009 * abs(departures[1][j, 1] + target[2])
                selected.append((float(loss), j, stroke, result, rows[j], [p[j] for p in departures]))
            return native

        note['tested'] += ranked(coarse_rows, coarse, 23)
        if not selected:
            return None, note
        selected.sort(key=lambda result: result[0])
        for seed in selected[:3]:
            j = seed[1]
            center = coarse_rows[j, 0]
            local_time = np.unique(np.clip(np.searchsorted(path[:, 0], center + np.array([-.014, 0., .014])), 0, len(path)-1))
            refined_rows = np.repeat(path[local_time], len(REFINE), axis=0)
            refined_settings = np.tile(coarse_settings[j] + REFINE, (len(local_time), 1))
            refined = self._variants(refined_rows, refined_settings, target)
            note['tested'] += ranked(refined_rows, refined, 8)
        selected.sort(key=lambda result: result[0])
        best = None
        for isolated, _, stroke, predicted, row, departure in selected[:12]:
            idx = np.searchsorted(path[:, 0], stroke.eta - .035)
            close = self.impact.verify_approach(path[idx], stroke)
            if close is None:
                continue
            measured = native_bounce(self.flight, close, half_width=a.table_half_width,
                                     half_length=a.table_half_length)
            note['verified'] += 1
            if measured is None:
                continue
            loss = np.linalg.norm(measured[:2] - target[:2]) + .009 * abs(close[1][1] + target[2])
            if best is None or loss < best[0]:
                best = loss, stroke, row, measured, close, predicted
            if loss < .022:
                break
        if best is None:
            return None, note
        _, stroke, row, landed, close, predicted = best
        note.update(eta_s=float(stroke.eta), strike_xyz=row[1:4].tolist(), blade_velocity=stroke.velocity.tolist(),
                    predicted_bounce=landed.tolist(), untracked_bounce=predicted.tolist(),
                    predicted_departure=close[1].tolist(), predicted_departure_spin=close[2].tolist())
        return stroke, note

    def _rescue(self):
        a = self.arena
        now = float(a.data.time)
        q = a.data.qpos[self.qpos:self.qpos + 3]
        v = a.data.qvel[self.qvel:self.qvel + 3]
        stroke, note = self._plan(self.target, q, v, now, short_ball=True)
        self.reports.append(dict(time_s=now, stage='net_same_aim', **note))
        if stroke is not None:
            self.stroke = stroke

    def refresh(self):
        a = self.arena
        if not a._received_bounce or self.stroke is None or a._last_hitter != 1:
            return
        if self.checked_bounce == self.reception or a._geom_ids['table'] in a._previous_touches:
            return
        left = self.stroke.start + self.stroke.eta - float(a.data.time)
        if left < .125:
            return
        self.checked_bounce = self.reception
        previous = next((r for r in reversed(self.reports) if 'strike_xyz' in r), None)
        forecast = self.flight.path(a.ball, a.velocity, a.spin, -1, bounced=True, horizon=min(.95, left + .030))
        if previous is None or not len(forecast):
            return
        patch = forecast[np.argmin(abs(forecast[:, 0] - left)), 1:4]
        deviation = float(np.linalg.norm(patch - np.asarray(previous['strike_xyz'])))
        if deviation < .024:
            return
        now = float(a.data.time)
        q = a.data.qpos[self.qpos:self.qpos + 3]
        v = a.data.qvel[self.qvel:self.qvel + 3]
        stroke, note = self._plan(self.target, q, v, now, short_ball=a.ball[1] < .22 and a.velocity[1] < 1.5)
        self.reports.append(dict(time_s=now, stage='bounce_refresh', deviation_m=deviation,
                                 replaced=stroke is not None, **note))
        if stroke is not None:
            self.stroke = stroke

    def advance(self):
        a = self.arena
        if a.card is not None and a._last_hitter == 1 and a.velocity[1] > .32 and self.reception != a.contacts:
            leg = len(self.requests)
            target = (np.asarray(a.card['diagnostic_target'], dtype=float)
                      if leg == 0 and 'diagnostic_target' in a.card else draw(a.card, leg))
            self.targets = target[None, :]
            self.requests.append(dict(leg=leg, target=target.tolist(), time_s=float(a.data.time),
                                      draw='grid' if leg == 0 and 'diagnostic_target' in a.card else PROFILE,
                                      reception=int(a.contacts), observed_ball=a.ball.tolist(),
                                      observed_incoming=a.velocity.tolist(), observed_spin=a.spin.tolist(),
                                      carriage=a.data.qpos[self.qpos:self.qpos + 7].tolist()))
        else:
            self.refresh()
        super().advance()


class FullTableArena(LiveArena):
    def __init__(self, *, cards, **settings):
        super().__init__(cards=cards, protocol=PROFILE, **settings)
        self.partner = FullTablePartner(self, targets=[FIXED], guard_table=True)


def arena(cards=(), *, protocol='random', **settings):
    if protocol != 'random':
        raise ValueError('Only the explicitly scoped full-table protocol is supplied here.')
    defaults = dict(strike_ready='lateral', width=384, height=288, clearance_guard=True,
                    fast_search=True, max_steps=MAX_CONTROL_STEPS, rate_scale=.8, velocity_guard=True,
                    motor_envelope=True, guard_table=True, net_rescue=True)
    full = FullTableArena(cards=cards, **(defaults | settings))
    if abs(full.table_half_width - TABLE_HALF_WIDTH) > 1e-8 or abs(full.table_half_length - TABLE_HALF_LENGTH) > 1e-8:
        full.close()
        raise ValueError('TT243 requires the regulation table.')
    return full
