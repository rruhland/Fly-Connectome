"""Trial a stock-body, camera-initialized fallback without changing the deployed actor."""

from argparse import ArgumentParser, Namespace
from itertools import product
from pathlib import Path
from time import process_time

import numpy as np

from . import tt243_full_table as deck
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import desired_shot
from .tt38_joint_mpc import AIM, DT, HORIZON, LEASE
from .tt4_transfer_trial import _hash, _read, _write
from .tt120_native_continuation import ContinuePlayer
from .tt244_fixed_stock_reach import StockReach

ROOT = Path('artifacts/tt246_receiver_pilot')
PLAN = ROOT / 'protocol.json'
SCORE_ONLY = 'ranked only when a real nominal blade contact separates, clears the net, and lands on the far half'


def windows(path, limits):
    """Use relaxed stock reach to prune, not authorize, a forecasted strike."""
    if not len(path):
        return path
    xyz = path[:, 1:4]
    possible = np.maximum(limits.generous_gap(xyz), limits.swept_gap(xyz)) <= 0.
    rows = path[possible & (path[:, 0] >= 3 * DT)]
    if not len(rows):
        return rows
    return rows[np.unique(np.round(np.linspace(0, len(rows) - 1, 4)).astype(int))]


class BodyFallback(ContinuePlayer):
    """Add reachable strike proposals only if ordinary search issued no legal lease."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reach = StockReach(self.engine.twin.model)
        self.last_authorized = -99
        self.next_body = 0

    def begin(self):
        super().begin()
        self.last_authorized = -99
        self.next_body = 0

    def search(self, tick, x, q, reference, base):
        count = len(self.notes)
        super().search(tick, x, q, reference, base)
        if len(self.notes) > count and self.notes[-1]['chosen'] is not None:
            self.last_authorized = tick

    def proposals(self, forecast, x, q, reference):
        body = self.engine.nominal
        axes = body.rates[:5] * self.engine.twin.rate_scale
        size = self.engine.twin.model.geom('ball').size[0]
        blade_half_depth = self.reach.thickness
        timeline = (1 + np.arange(HORIZON)) * DT
        fragments = [s for s, _ in self.priors.priors(x, q, reference, 3)]
        specs = []
        for row in forecast:
            eta, p, v = row[0], row[1:4], row[4:7]
            hit = min(HORIZON - 1, max(2, int(round(eta / DT))))
            for pace, loft, offset in product((4.9, 6.3), (.015, .13), (0., .025)):
                normal = desired_shot(p, v, 1, (0., .71), pace) + [0., 0., loft]
                normal /= np.linalg.norm(normal)
                center = p - normal * (size + blade_half_depth) + [0., 0., offset]
                joints, (at, face, linear, angular) = self.geometry.fit(center, normal, q[:5])
                if face @ normal < .83 or np.linalg.norm(at - center) > self.reach.radius + size:
                    continue
                # Lead room comes only from stock angle/rate ranges and the measured
                # actuator reference. Actual speed, torque and clearance are screened below.
                if np.any(np.abs(joints - reference[:5]) > axes * (eta + DT)):
                    continue
                align = abs((at-p) @ face + size + blade_half_depth)
                tangent = np.linalg.norm(np.cross(at-p, face))
                if align > .045 or tangent > .075:
                    continue
                specs.append((float(align + tangent + .015 * (1. - face @ normal)), hit, eta,
                              joints, linear, angular, normal))
        # Breadth across arrival times comes before finer geometric ranking.
        specs.sort(key=lambda r: r[0])
        ordered, deferred, seen = [], [], set()
        for spec in specs:
            hit = spec[1]
            (deferred if hit in seen else ordered).append(spec)
            seen.add(hit)
        candidates = []

        def append(goal):
            candidates.append(np.c_[np.clip(goal, self.geometry.low, self.geometry.high),
                                    np.full(HORIZON, reference[5])])

        for _, hit, eta, joints, linear, angular, normal in (ordered + deferred)[:6]:
            # Transport the actually rewarded motor waveform to the reachable joint pose.
            # A nominal map only selects if the result is independently legal, not if it touches.
            for old in fragments[:2]:
                residual = old[:, :5] - old[hit, :5]
                append(joints + .82 * residual)
            direction = np.linalg.lstsq(np.r_[linear, .042 * angular, .013 * np.eye(5)],
                                         np.r_[normal, np.zeros(8)], rcond=None)[0]
            direction /= max(1., float(np.max(abs(direction) / axes)))
            append(np.broadcast_to(joints, (HORIZON, 5)))
            for speed, lead in ((.65, .027), (1.05, .042)):
                append(joints + np.clip(timeline - eta + lead, -.13, .07)[:, None] * direction * speed)
        return candidates

    def step(self, tick, eye, x, q, reference, base):
        command = super().step(tick, eye, x, q, reference, base)
        # Keep the stock tracker, field, authority and leases. A rejected proposal
        # is observational only. A non-rejected one enters the same command writer.
        if tick < self.next_body or 0 <= tick - self.last_authorized < LEASE:
            return command
        if x is None or x[4] >= -.9 or x[1] >= 0.:
            return command
        self.next_body = tick + 5
        started = process_time()
        if not self.engine.sync():
            return command
        plant = self.engine.twin  # independently populated from this tick's stereo and encoders
        forecast = windows(self.engine.nominal.flight.path(plant.ball, plant.velocity, plant.spin,
                           1, plant._received_bounce, horizon=HORIZON * DT), self.reach)
        candidates = self.proposals(forecast, x, q, reference) if len(forecast) else []
        item = dict(tick=tick, diagnostic='body_fallback', bounced=bool(plant._received_bounce),
                    p=x[:3].tolist(), windows=forecast[:, :4].tolist(), proposed=len(candidates),
                    contact_trials=0, legal_trials=0, best_separation_m=2., chosen=None)
        self.diag['body_screens'] += 1
        if candidates:
            f, _, _, _, contact = self.trial(candidates)
            rank = np.argsort(f, kind='stable')[:8]
            reduced = [candidates[i] for i in rank]
            loss, legal, _, values, _ = self.trial(reduced, long=True)
            item.update(best_separation_m=float(np.min(contact[:, 0])), contact_trials=int(np.sum(contact[:, 1] > 0.)),
                        legal_trials=int(np.sum(legal)))
            if legal.any():
                indices = np.flatnonzero(legal)
                top = indices[np.argsort(loss[indices], kind='stable')[:4]]
                agree, risk = self.uncertainty([reduced[i] for i in top], loss[top])
                eligible = np.flatnonzero(agree > 0)
                if len(eligible):
                    m = int(eligible[np.argmin(risk[eligible])])
                    i = top[m]
                    self.best, self.tick, self.lease = reduced[i], tick, LEASE
                    self.last_authorized = tick
                    self.diag['body_issued'] += 1
                    self.diag['screened_ticks'] += 1
                    item.update(chosen='body_reach', robust=int(agree[m]), score=float(risk[m]),
                                contact_delay_s=float(values[i, 1]), target_errors=values[i, 3:10].tolist())
                    command = self.best[0]
        self.notes.append(item)
        self.diag['body_cpu_s'] += process_time() - started
        return command


def seal(feeds):
    p = deck.checked(feeds)
    protocol = dict(schema='tt246-optical-stock-body-fallback-1', assessment=p['assessment'],
                    parent_plan_sha256=_hash(deck.PLAN), source_sha256=_hash(deck.SOURCE),
                    policy_sha256=_hash(Path(__file__)),
                    assignment='All 12 matched TT243 held starts. One exploratory engineering pilot, frozen TT211 post-32 motor fragments, no live updates or adoption claim. Unchanged native TT243 arena, referee and safety cuts.',
                    criterion='Count actual legal own returns and exact first offers, not native trial votes or touches. Compare all draws to the stock frozen actor. Distinguish already observed baseline from a new confirmation.',
                    fallback=dict(authority=SCORE_ONLY, window='camera-estimated post-rebound flight intersected with a relaxed stock blade envelope', budget='no more than 30 short branches, eight long branches, four two-perturbation finalists each screen', frozen=True))
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists() and _read(PLAN) != protocol:
        raise ValueError('Changed sealed TT246 pilot')
    if not PLAN.exists():
        _write(PLAN, protocol)
    return p, protocol


def run(feeds):
    p, protocol = seal(feeds)
    out = ROOT / 'body.json.gz'
    deck.evaluate(Namespace(n=len(protocol['assessment']), mode='frozen', deck='assessment',
                            cap=p['cap'], feeds=feeds, resume=out.exists()),
                  deck.SOURCE, PLAN, out, 'full', BodyFallback)


def first_signature(row):
    first = next(iter(row['placements']['delivered']), None)
    return None if first is None else digest_json([first['far_contact'], first['near_bounce']])


def report():
    stock, variant = [_read(f) for f in (deck.ROOT / 'full.json.gz', ROOT / 'body.json.gz')]
    if stock['cards'] != variant['cards'] or stock['carry_sha256'] != variant['carry_sha256']:
        raise ValueError('Stock and body pilot mismatch')
    rows = []
    for c, a, b in zip(variant['cards'][:len(variant['rows'])], stock['rows'][:len(variant['rows'])],
                       variant['rows'], strict=True):
        if a['memory'] != b['memory'] or b['memory']['before'] != b['memory']['after']:
            raise ValueError('Frozen actor change altered the awarded motor memory')
        an, bn = first_signature(a), first_signature(b)
        diff = next((i for i, (u, v) in enumerate(zip(a['actions'], b['actions'])) if u != v), None)
        rows.append(dict(id=c['id'], same_physical_opening=an == bn and an is not None,
                         first_command_difference_tick=diff, stock=a['score']['learner'], body=b['score']['learner'],
                         stock_replies=a['score']['opponent'], body_replies=b['score']['opponent'],
                         body_issued=b['planner'].get('body_issued', 0), body_cpu_s=b['planner'].get('body_cpu_s', 0.),
                         searches_with_body_proposal=sum(s.get('proposed', 0) > 0 for s in b['searches'])))
    summary = dict(pairs=len(rows), same_physical_opening=sum(r['same_physical_opening'] for r in rows),
                   stock_pay=sum(r['stock'] for r in rows), body_pay=sum(r['body'] for r in rows),
                   improved=sum(r['body'] > r['stock'] for r in rows), regressed=sum(r['body'] < r['stock'] for r in rows),
                   observation='Zero-return and empty-no-legal-branch games stay in the denominator. The fallback never learns from this examination.', rows=rows)
    _write(ROOT / 'summary.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('seal', 'run', 'report'))
    p.add_argument('--feeds', type=Path, default=deck.FEEDS)
    a = p.parse_args()
    if a.stage == 'run':
        run(a.feeds)
    elif a.stage == 'report':
        report()
    else:
        seal(a.feeds)
