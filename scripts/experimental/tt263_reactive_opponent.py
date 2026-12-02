"""Independently draw a weighted target portfolio and commit to one native feasible reply."""

from pathlib import Path

import numpy as np

from .tt29_partner_fast import NetRescuePracticePartner
from .tt37_opponent import MAX_CONTROL_STEPS
from .tt256_reachable_opponent import ReachableArena
from . import tt261_sector_opponent as sector

ROOT = Path('artifacts/tt263_reactive_opponent')
PROFILE = 'tt263-reactive-reachable-v1'
ATLAS = sector.INNER
ROUTES = sector.ROUTES
SECTORS = sector.SECTORS
WEIGHTS = (.26, .185, .185, .185, .185)
MAX_TARGETS = len(SECTORS)
atlas = sector.atlas


def rng(card, leg, domain):
    if leg < 0:
        raise ValueError('physical reply index must be nonnegative')
    return np.random.default_rng([int(card['seed']), domain, 263151] if leg == 0 else
                                 [int(card['reply_seed']), int(leg), domain, 263179])


def sector_sample(s, random):
    if s == 'core':
        return random.uniform(*np.asarray(sector.CORE_AIM).T).tolist()
    anchors = atlas().anchors[s]
    center = anchors[random.integers(len(anchors))]
    lo, hi = np.asarray(sector.BOUNDS[s]).T
    p = random.uniform(np.maximum(lo, center-sector.AIM_JITTER), np.minimum(hi, center+sector.AIM_JITTER))
    pace = random.uniform(2.75, 3.60) if s == 'forward_low' else random.uniform(3.10, 3.95)
    return [*p.tolist(), float(pace)]


def portfolio(card, leg):
    """Independent exponential-race permutation, followed by in-sector continuous draws."""
    perm = np.argsort(rng(card, leg, 0).exponential(size=len(SECTORS)) / WEIGHTS, kind='stable')
    order = [SECTORS[j] for j in perm]
    fixed = card.get('commission_sector') if not leg else None
    if fixed is not None:
        if fixed not in SECTORS:
            raise ValueError('unknown stationary diagnostic first sector')
        order = [fixed] + [s for s in order if s != fixed]
    result = []
    for rank, s in enumerate(order[:MAX_TARGETS]):
        goal = list(sector.draw(card, leg)) if rank == 0 and fixed else sector_sample(s, rng(card, leg, 1+SECTORS.index(s)))
        result.append(dict(rank=rank, sector=s, target=goal))
    return result


def draw(card, leg):
    """Compatibility with ordinary course draw validators. This is the FIRST proposal."""
    return portfolio(card, leg)[0]['target']


class ReactivePartner(sector.SectorPartner):
    def _plan(self, target, position, velocity, now, *, short_ball=False):
        req = self.requests[-1]
        first_sector, first_target = req['sector'], req['target']
        locked = req['selected_index']
        choices = [req['portfolio'][locked]] if locked is not None else req['portfolio']
        tried = []
        stroke, report = None, None
        # The predictor's incoming path is determined by the same current ball
        # and table state for every trial. Memoize locally for this call only.
        previous_path = self.flight.path
        ready_path = None

        def path_once(*args, **kwargs):
            nonlocal ready_path
            if ready_path is None:
                ready_path = previous_path(*args, **kwargs)
            return ready_path

        self.flight.path = path_once
        try:
            for option in choices:
                req['sector'], req['target'] = option['sector'], option['target']
                stroke, note = super()._plan(np.asarray(option['target']), position, velocity, now,
                                            short_ball=short_ball)
                tried.append(dict(rank=option['rank'], sector=option['sector'],
                    windows=note['windows'], verified=note['verified'],
                    isolated_legal_bounces=note['native_first_bounce_candidates'],
                    same_sector_geometry=note['same_sector_geometry_candidates'],
                    qualified=note['qualified_candidates'], accepted=stroke is not None))
                report = note
                if stroke is not None:
                    if locked is None:
                        req['selected_index'] = option['rank']
                        req['selected_sector'] = option['sector']
                        req['selected_target'] = option['target']
                        req['commit_time_s'] = now
                    self.target = np.asarray(option['target'])
                    break
                if note['windows'] == 0:
                    # All later options share the empty far interception path.
                    break
        finally:
            req['sector'], req['target'] = first_sector, first_target
            self.flight.path = previous_path
        report.update(reception=req['reception'], leg=req['leg'], first_sector=first_sector,
                    selected_index=req['selected_index'], selected_sector=req['selected_sector'],
                    selected_target=req['selected_target'], selected_previously=locked is not None,
                    portfolio_checks=tried)
        return stroke, report

    def advance(self):
        a = self.arena
        if a.card is not None and a._last_hitter == 1 and a.velocity[1] > .32 and self.reception != a.contacts:
            leg = len(self.requests)
            options = portfolio(a.card, leg)
            first = options[0]
            self.targets = np.array([first['target']])
            self.requests.append(dict(leg=leg, target=first['target'], sector=first['sector'], draw=PROFILE,
                portfolio=options, selected_index=None, selected_sector=None, selected_target=None,
                commit_time_s=None, time_s=float(a.data.time), reception=int(a.contacts),
                observed_ball=a.ball.tolist(), observed_incoming=a.velocity.tolist(), observed_spin=a.spin.tolist(),
                carriage=a.data.qpos[self.qpos:self.qpos+7].tolist()))
        self._refresh_bounce()
        NetRescuePracticePartner.advance(self)


class ReactiveArena(ReachableArena):
    def __init__(self, *, cards, **settings):
        super().__init__(cards=cards, atlas=atlas().inner, **settings)
        self.partner = ReactivePartner(self, support=atlas())

    def point_placements(self):
        actual = super().point_placements()
        for row in actual['delivered']:
            request = actual['requested'][row['leg']]
            row.update(first_sector=request['sector'], selected_sector=request['selected_sector'],
                       selected_target=request['selected_target'], selected_index=request['selected_index'])
        return actual


def arena(cards=(), *, protocol='random', **settings):
    if protocol not in ('random', PROFILE):
        raise ValueError('Unknown reactive fixed-stock opponent protocol')
    defaults = dict(strike_ready='lateral', width=384, height=288, clearance_guard=True, fast_search=True,
                    max_steps=MAX_CONTROL_STEPS, rate_scale=.8, velocity_guard=True, motor_envelope=True,
                    guard_table=True, net_rescue=True)
    return ReactiveArena(cards=cards, **(defaults | settings))
