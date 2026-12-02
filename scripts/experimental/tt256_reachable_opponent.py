"""Regulation far partner restricted to actual flight through attained stock blade patches."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .tt4_arena import TABLE_HALF_LENGTH, TABLE_HALF_WIDTH
from .tt4_transfer_trial import _read
from .tt29_partner_fast import NetRescuePracticePartner
from .tt31_curriculum_opponent import FIXED
from .tt37_opponent import LiveArena, LivePartner, MAX_CONTROL_STEPS
from .tt253_native_bounce import bounce as native_bounce

ROOT = Path('artifacts/tt256_stock_reachable')
ATLAS = ROOT / 'atlas.json.gz'
PROFILE = 'tt256-stock-reach-v1'
FIELDS = ('receiver_x_m', 'receiver_y_m', 'receiver_z_m', 'toward_near_mps')
BOUNDS = ((-.30, .30), (-1.34, -1.22), (1.01, 1.12), (3.15, 4.05))
INTERIOR = .046
# These are proposal-level flight bands, not a claim of attainable next joint motion.
FLIGHT_TIME = (.42, .98)
PHASE_SLACK = .27
Y_SPEED = (2.15, 4.85)
LATERAL_SPEED = 1.50
VERTICAL_SPEED = (-2.00, 1.55)
NORMAL_SPEED = .55


def draw(card, leg):
    """One independent continuous request per new opponent reception, no retries of the law."""
    if leg < 0:
        raise ValueError('expected a nonnegative physical reply index')
    rng = np.random.default_rng([int(card['seed']), 256121] if not leg else
                                [int(card['reply_seed']), int(leg), 256137])
    lo, hi = np.asarray(BOUNDS).T
    return tuple(rng.uniform(lo, hi))


class Atlas:
    """Certified finite contact patches at physically attained CAD-clear stock poses."""

    def __init__(self, document):
        self.rows = document['witnesses']
        self.pivot = np.asarray(document.get('stock_pivot_xyz', [np.nan, np.nan, np.nan]))
        if not self.rows or document['schema'] != PROFILE:
            raise ValueError('Need the stock-reach atlas')
        self.ball_radius = document['ball_radius_m']
        self.thickness = document['blade_half_thickness_m']
        if not INTERIOR <= document['blade_radius_m'] - .020:
            raise ValueError('Support must leave physical blade rim reserve')
        self.normal = np.asarray([r['normal'] for r in self.rows])
        self.center = np.asarray([r['blade'] for r in self.rows])
        self.clock = np.asarray([r['lead_s'] for r in self.rows])
        self.clearance = np.asarray([r['cad_clearance_m'] for r in self.rows])
        self.earned = np.asarray([r['kind'] == 'earned' for r in self.rows])
        self.plane = np.einsum('ij,ij->i', self.normal, self.center) + self.ball_radius + self.thickness
        if not (np.isfinite(self.normal).all() and np.isfinite(self.center).all()
                and np.allclose(np.linalg.norm(self.normal, axis=1), 1., atol=1e-7)
                and np.all(self.clearance >= .008)
                and np.all((self.clock >= .44) & (self.clock <= .91))):
            raise ValueError('Atlas contains invalid attained contact patches')

    def screen(self, path, target=None, *, timing=True):
        """Find exact linear plane crossings, with signed inward speed and finite face area.

        Path may have extra spin columns. Its clock is relative to the far blade's
        separation. timing=False classifies geometry without the transfer context.
        """
        p = np.asarray(path, dtype=float)
        if p.ndim != 2 or p.shape[1] < 7 or len(p) < 2:
            return None
        # Preselect nearby witness centers to avoid evaluating each native flight
        # against every part of the atlas. Extra width is ball offset + face radius.
        box_lo = p[:, 1:4].min(axis=0) - .080
        box_hi = p[:, 1:4].max(axis=0) + .080
        keep = np.flatnonzero(np.all((self.center >= box_lo) & (self.center <= box_hi), axis=1))
        if not len(keep):
            return None
        signed = p[:, 1:4] @ self.normal[keep].T - self.plane[keep]
        step, local = np.nonzero((signed[:-1] >= 0.) & (signed[1:] < 0.)
                                & (np.diff(p[:, 0])[:, None] < .009))
        if not len(step):
            return None
        idx = keep[local]
        amp = signed[step, local] / (signed[step, local] - signed[step + 1, local])
        state = p[step, :7] + amp[:, None] * (p[step + 1, :7] - p[step, :7])
        v, t = state[:, 4:7], state[:, 0]
        norm_speed = -np.einsum('ij,ij->i', v, self.normal[idx])
        delta = state[:, 1:4] - self.center[idx] - (self.ball_radius + self.thickness) * self.normal[idx]
        radial = np.linalg.norm(delta, axis=1)
        qualified = (radial <= INTERIOR) & (norm_speed >= NORMAL_SPEED)
        if timing:
            qualified &= ((t >= FLIGHT_TIME[0]) & (t <= FLIGHT_TIME[1])
                          & (abs(t - self.clock[idx]) <= PHASE_SLACK)
                          & (-v[:, 1] >= Y_SPEED[0]) & (-v[:, 1] <= Y_SPEED[1])
                          & (abs(v[:, 0]) <= LATERAL_SPEED)
                          & (v[:, 2] >= VERTICAL_SPEED[0]) & (v[:, 2] <= VERTICAL_SPEED[1]))
        ii = np.flatnonzero(qualified)
        if not len(ii):
            return None
        k = ii[np.argmin(radial[ii] + (.025 * abs(t[ii] - self.clock[idx[ii]]) if timing else 0.))]
        row = self.rows[idx[k]]
        return dict(state=state[k].tolist(), radial_m=float(radial[k]), inward_mps=float(norm_speed[k]),
                    support_index=int(idx[k]), support=row['kind'], witness_release=row['release'],
                    candidate_count=int(len(ii)), earned_candidate_count=int(self.earned[idx[ii]].sum()),
                    phase_difference_s=float(t[k]-self.clock[idx[k]]), cad_clearance_m=row['cad_clearance_m'])


@lru_cache(maxsize=4)
def load_atlas(path=ATLAS):
    return Atlas(_read(path))


class ReachablePartner(LivePartner):
    def __init__(self, arena, *, atlas):
        self.atlas = atlas
        self.qualified = []
        super().__init__(arena, targets=[FIXED], guard_table=True, verify_approach=True)

    def _outgoing(self, position, velocity, spin, min_y):
        a = self.arena
        departure = position, velocity, spin
        # TT253 is the exact compiled native first-bounce test. The second
        # compiled native flight enumerates post-bounce knots and rejects net.
        bounce = native_bounce(self.flight, departure, half_width=a.table_half_width,
                               half_length=a.table_half_length)
        if bounce is None:
            return np.empty((0, 7))
        solved = super()._outgoing(*departure, min(min_y, -1.82))
        supported = self.atlas.screen(solved)
        if supported is None:
            return np.empty((0, 7))
        supported['predicted_bounce'] = bounce.tolist()
        self.qualified.append((velocity.tolist(), spin.tolist(), supported))
        return solved

    def _plan(self, target, position, velocity, now, *, short_ball=False):
        self.qualified = []
        stroke, note = super()._plan(target, position, velocity, now, short_ball=short_ball)
        note['qualified_candidates'] = len(self.qualified)
        if stroke is not None:
            choices = [evidence for v, w, evidence in self.qualified
                       if v == note['predicted_departure'] and w == note['predicted_departure_spin']]
            if not choices:
                raise ValueError('Powered opponent selected an unqualified departure')
            note['reach_certificate'] = choices[0]
        return stroke, note

    def advance(self):
        a = self.arena
        if a.card is not None and a._last_hitter == 1 and a.velocity[1] > .32 and self.reception != a.contacts:
            leg = len(self.requests)
            target = draw(a.card, leg)
            self.targets = np.array([target])
            self.requests.append(dict(leg=leg, target=list(target), time_s=float(a.data.time), draw=PROFILE,
                reception=int(a.contacts), observed_ball=a.ball.tolist(), observed_incoming=a.velocity.tolist(),
                observed_spin=a.spin.tolist(), carriage=a.data.qpos[self.qpos:self.qpos+7].tolist()))
        self._refresh_bounce()
        # Inherited rescue may retry the same target, never draw or substitute one.
        NetRescuePracticePartner.advance(self)


class ReachableArena(LiveArena):
    def __init__(self, *, cards, atlas, **settings):
        # The base 'random' string retains its refresh/rescue implementation.
        super().__init__(cards=cards, protocol='random', **settings)
        if (self.fixture != 'table-edge' or self.paddle_grip != 'straight'
                or not np.allclose([self.table_half_width, self.table_half_length],
                                   [TABLE_HALF_WIDTH, TABLE_HALF_LENGTH], rtol=0., atol=1e-8)
                or not np.allclose(atlas.pivot, self.data.body('learner_shoulder').xpos, rtol=0., atol=1e-8)
                or not np.allclose([atlas.ball_radius, atlas.thickness],
                                   [self.model.geom('ball').size[0], self.model.geom('learner_racket').size[1]],
                                   rtol=0., atol=1e-8)):
            self.close()
            raise ValueError('TT256 evidence belongs to the stock regulation table-edge fixture')
        self.partner = ReachablePartner(self, atlas=atlas)


def arena(cards=(), *, protocol='random', atlas_path=ATLAS, **settings):
    if protocol not in ('random', PROFILE):
        raise ValueError('Only the stock reachable opponent law is available here')
    defaults = dict(strike_ready='lateral', width=384, height=288, clearance_guard=True,
                    fast_search=True, max_steps=MAX_CONTROL_STEPS, rate_scale=.8, velocity_guard=True,
                    motor_envelope=True, guard_table=True, net_rescue=True)
    return ReachableArena(cards=cards, atlas=load_atlas(Path(atlas_path)), **(defaults | settings))
