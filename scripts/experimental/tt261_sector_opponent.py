"""Second-stage stock-arm opponent with independently drawn, geometrically supported sectors."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .tt4_transfer_trial import _hash, _read
from .tt29_partner_fast import FastPracticePartner, NetRescuePracticePartner
from .tt37_opponent import MAX_CONTROL_STEPS
from .tt253_native_bounce import bounce as native_bounce
from .tt256_reachable_opponent import ATLAS as INNER, ReachableArena, ReachablePartner, load_atlas

ROOT = Path('artifacts/tt261_sector_opponent')
ROUTES = Path('artifacts/tt259_stock_sweep/native-routes.json.gz')
ROUTE_INDEX = ROUTES.with_name('summary.json')
PROFILE = 'tt261-stock-sector-v1'
FIELDS = ('receiver_x_m', 'receiver_y_m', 'receiver_z_m', 'toward_near_mps')
SECTORS = ('core', 'left', 'right', 'high', 'forward_low')
WEIGHTS = (.40, .15, .15, .15, .15)
CORE_AIM = ((-.30, .30), (-1.34, -1.22), (1.01, 1.12), (3.15, 4.05))
BOUNDS = {
    'left': ((-.411, -.324), (-1.65, -1.285), (.965, 1.16)),
    'right': ((.324, .427), (-1.65, -1.30), (.925, 1.16)),
    'high': ((-.240, .220), (-1.67, -1.31), (1.157, 1.263)),
    'forward_low': ((-.245, .245), (-1.255, -1.02), (.89, .990)),
}
AIM_JITTER = np.array([.018, .027, .016])
TARGET_MARGIN = np.array([.075, .105, .065])
PATCH_RADIUS = .030
WITNESS_NORMAL_Y = .55
DIRECTION_MATCH = .925
PHASE_DURATION = (.43, .92)
WITNESS_SLACK = .285
Y_SPEED = (2.1, 4.85)
VERTICAL_SPEED = (-2.35, 1.75)


class SectorAtlas:
    """Two evidence sources. Only the new native ingress-tested routes admit expansion."""

    def __init__(self, source, reference):
        self.inner = load_atlas()
        self.sectors = {}
        self.anchors = {}
        if reference['program_paths_sha256'] != _hash(ROUTES) or reference['atlas_sha256'] != _hash(INNER):
            raise ValueError('Independent motion receipt does not match the fixed-arm geometry')
        self.ingress = np.asarray(reference['eligibility']['ingress_velocities_mps'])
        self.ingress /= np.linalg.norm(self.ingress, axis=1, keepdims=True)
        for sector, bounds in BOUNDS.items():
            lo, hi = np.asarray(bounds).T
            rows = []
            for route in source['rows']:
                for hit in route['attained']:
                    p = np.asarray(hit['ball_center'])
                    if (np.all((p >= lo - .012) & (p <= hi + .012)) and hit['normal'][1] >= WITNESS_NORMAL_Y
                            and hit['clearance_lower_bound_m'] >= .008 and hit['ingress_vectors']):
                        rows.append(dict(hit, program=route['program']['id']))
            if len({r['program'] for r in rows}) < 2:
                raise ValueError(f'Missing independently attained adjacent routes in {sector}')
            self.sectors[sector] = (
                rows, np.asarray([r['ball_center'] for r in rows]), np.asarray([r['normal'] for r in rows]),
                np.asarray([r['lead_s'] for r in rows]),
                np.asarray([[j in r['ingress_vectors'] for j in range(len(self.ingress))] for r in rows]),
            )
            tile = {}
            for r in rows:
                p = np.asarray(r['ball_center'])
                if np.all((p >= lo) & (p <= hi)):
                    # Do not overweight an endpoint revisited by successive command-clock samples.
                    tile.setdefault(tuple(np.floor(p / [.042, .070, .040]).astype(int)), p)
            self.anchors[sector] = np.asarray(list(tile.values()))
            if len(self.anchors[sector]) < 2:
                raise ValueError(f'Missing continuously sampleable anchor patches in {sector}')

    def screen(self, path, sector, target=None, *, timing=True, witness_index=None):
        if sector == 'core':
            return self.inner.screen(path, timing=timing)
        p = np.asarray(path)
        if p.ndim != 2 or p.shape[1] < 7 or len(p) < 2:
            return None
        rows, centers, normal, clock, allowed = self.sectors[sector]
        signed = p[:, 1:4] @ normal.T - np.einsum('ij,ij->i', centers, normal)
        step, idx = np.nonzero((signed[:-1] >= 0.) & (signed[1:] < 0.)
                               & (np.diff(p[:, 0])[:, None] <= .008))
        if not len(step):
            return None
        mix = signed[step, idx] / (signed[step, idx] - signed[step + 1, idx])
        state = p[step, :7] + mix[:, None] * (p[step+1, :7] - p[step, :7])
        xyz, velocity = state[:, 1:4], state[:, 4:7]
        radial = np.linalg.norm(xyz - centers[idx], axis=1)
        inward = -np.einsum('ij,ij->i', velocity, normal[idx])
        unit = velocity / np.maximum(np.linalg.norm(velocity, axis=1, keepdims=True), 1e-9)
        approaches = (unit @ self.ingress.T >= DIRECTION_MATCH) & allowed[idx]
        lo, hi = np.asarray(BOUNDS[sector]).T
        good = ((inward >= .55) & (radial <= PATCH_RADIUS) & np.any(approaches, axis=1)
                & np.all((xyz >= lo) & (xyz <= hi), axis=1))
        if witness_index is not None:
            good &= idx == witness_index
        offset = abs(state[:, 0] - clock[idx])
        if timing:
            good &= ((state[:, 0] >= PHASE_DURATION[0]) & (state[:, 0] <= PHASE_DURATION[1])
                     & (offset <= WITNESS_SLACK) & (-velocity[:, 1] >= Y_SPEED[0])
                     & (-velocity[:, 1] <= Y_SPEED[1]) & (abs(velocity[:, 0]) <= 1.55)
                     & (velocity[:, 2] >= VERTICAL_SPEED[0]) & (velocity[:, 2] <= VERTICAL_SPEED[1]))
        distance = np.zeros(len(step))
        if target is not None:
            error = abs(xyz - np.asarray(target)[:3])
            good &= np.all(error <= TARGET_MARGIN, axis=1)
            distance = np.linalg.norm(error, axis=1)
        feasible = np.flatnonzero(good)
        if not len(feasible):
            return None
        k = feasible[np.argmin(radial[feasible] + .025 * offset[feasible] + .35 * distance[feasible])]
        row = rows[idx[k]]
        return dict(state=state[k].tolist(), support_index=int(idx[k]), support='independent_stock_motion',
                    program=row['program'], radial_m=float(radial[k]), inward_mps=float(inward[k]),
                    direction_matches=np.flatnonzero(approaches[k]).tolist(),
                    lead_difference_s=float(offset[k]), target_error_m=float(distance[k]),
                    candidate_count=int(len(feasible)), cad_lower_m=row['clearance_lower_bound_m'])


@lru_cache(maxsize=1)
def atlas():
    return SectorAtlas(_read(ROUTES), _read(ROUTE_INDEX))


def _rng(card, leg, domain):
    if leg < 0:
        raise ValueError('expected a physical reply index')
    return np.random.default_rng([int(card['seed']), domain, 261311] if not leg else
                                 [int(card['reply_seed']), int(leg), domain, 261329])


def sector_for(card, leg):
    if leg == 0 and 'commission_sector' in card:
        s = card['commission_sector']
        if s not in SECTORS:
            raise ValueError('unknown diagnostic sector')
        return s
    return str(_rng(card, leg, 5).choice(SECTORS, p=WEIGHTS))


def draw(card, leg):
    """First draw the sector, then a continuous physical target inside its support."""
    sector = sector_for(card, leg)
    rng = _rng(card, leg, 7)
    if sector == 'core':
        return tuple(rng.uniform(*np.asarray(CORE_AIM).T))
    anchors = atlas().anchors[sector]
    center = anchors[rng.integers(len(anchors))]
    lo, hi = np.asarray(BOUNDS[sector]).T
    point = rng.uniform(np.maximum(lo, center - AIM_JITTER), np.minimum(hi, center + AIM_JITTER))
    pace = rng.uniform(2.75, 3.60) if sector == 'forward_low' else rng.uniform(3.10, 3.95)
    return tuple([*point, pace])


class SectorPartner(ReachablePartner):
    def __init__(self, a, *, support):
        self.support = support
        super().__init__(a, atlas=support.inner)

    def _outgoing(self, position, velocity, spin, min_y):
        req = self.requests[-1]
        if req['sector'] == 'core':
            return super()._outgoing(position, velocity, spin, min_y)
        a = self.arena
        departure = position, velocity, spin
        bounce = native_bounce(self.flight, departure, half_width=a.table_half_width,
                               half_length=a.table_half_length)
        if bounce is None:
            return np.empty((0, 7))
        self.leg_native_bounces += 1
        path = FastPracticePartner._outgoing(self, *departure, min(min_y, -1.82))
        geom = self.support.screen(path, req['sector'], timing=False)
        if geom:
            self.leg_geometry += 1
        evidence = self.support.screen(path, req['sector'], req['target'])
        if evidence is None:
            return np.empty((0, 7))
        self.qualified.append((velocity.tolist(), spin.tolist(), dict(evidence, predicted_bounce=bounce.tolist())))
        return path

    def _plan(self, target, position, velocity, now, *, short_ball=False):
        self.leg_native_bounces = self.leg_geometry = 0
        stroke, note = super()._plan(target, position, velocity, now, short_ball=short_ball)
        req = self.requests[-1]
        note.update(sector=req['sector'], native_first_bounce_candidates=self.leg_native_bounces,
                    same_sector_geometry_candidates=self.leg_geometry)
        return stroke, note

    def advance(self):
        a = self.arena
        if a.card is not None and a._last_hitter == 1 and a.velocity[1] > .32 and self.reception != a.contacts:
            leg = len(self.requests)
            sector, target = sector_for(a.card, leg), draw(a.card, leg)
            self.targets = np.array([target])
            self.requests.append(dict(leg=leg, target=list(target), time_s=float(a.data.time), draw=PROFILE,
                reception=int(a.contacts), sector=sector, observed_ball=a.ball.tolist(),
                observed_incoming=a.velocity.tolist(), observed_spin=a.spin.tolist(),
                carriage=a.data.qpos[self.qpos:self.qpos+7].tolist()))
        self._refresh_bounce()
        NetRescuePracticePartner.advance(self)


def arena(cards=(), *, protocol='random', **settings):
    if protocol not in ('random', PROFILE):
        raise ValueError('Invalid second-stage fixed-stock protocol')
    defaults = dict(strike_ready='lateral', width=384, height=288, clearance_guard=True,
                    fast_search=True, max_steps=MAX_CONTROL_STEPS, rate_scale=.8,
                    velocity_guard=True, motor_envelope=True, guard_table=True, net_rescue=True)
    a = ReachableArena(cards=cards, atlas=atlas().inner, **(defaults | settings))
    a.partner = SectorPartner(a, support=atlas())
    return a
