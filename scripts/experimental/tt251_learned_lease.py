"""Freeze one genuine paired lesson and test the same continuation on new native arrivals."""

from argparse import ArgumentParser, Namespace
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt248_rebound_lease as old
from .tt19_view_full_game import digest_json
from .tt31_curriculum import card as build_card
from .tt33_joint import FAR_COMMAND, Vision, resources
from .tt37_joint_capture import observed
from .tt37_visual_inertia import LearnedOptics
from .tt4_transfer_trial import _hash, _read, _write
from .tt120_native_continuation import ContinuePlayer

ROOT = Path('artifacts/tt251_learned_lease')
PLAN = ROOT / 'protocol.json'
LESSON = ROOT / 'lesson.json'
SOURCE = old.ROOT / 'held-tail.json.gz'
SCALES = np.array([.29, .24, .24, .80, 1.35, 1.5, .095, .70, .72, .75, .83, 1.15])
PAIR_IDS = (11886, 12330, 11886, 12330)
SEED = 25102762


def lesson_context(card, row, anchor, diff):
    """Recover the public state at the first changed control from the exact tape."""
    d = old._read(old.STOCK)
    state = None
    with old.centered(d['ready']), closing(old.benchmark.GAME_PROFILE['full']()) as a:
        a.launch(row['shot'], card=card)
        a.partner.reset(seed=card['seed'])
        renderer, rig, *_ = resources(a)
        eye = Vision(rig, a.control_dt, raw=True)
        eye.eye = LearnedOptics(eye.eye, old.benchmark.prior.course.OPTIC)
        with closing(renderer):
            for tick, u in enumerate(row['actions']):
                if tick <= diff:
                    q = a.joints.copy()
                    x = observed(eye, tick, renderer.capture() if tick % 2 == 0 else None, q)
                    if tick == diff:
                        if x is None:
                            raise ValueError('Genuine first learning opportunity had no stereo state')
                        eta = anchor['contact_delay_s'] - (diff - anchor['tick']) * old.DT
                        state = features(x, q, eta)
                a.exchange(u, FAR_COMMAND)
        if digest_json(a.events) != digest_json(row['events']):
            raise ValueError('Original demonstration not independently matched')
    return state


def features(x, q, eta):
    return np.r_[x, eta, q[:5]]


def reward(row):
    offered = row['placements']['delivered']
    if not offered:
        return None
    pay = bool(offered[0]['near_landed'])
    return float(pay) + .40 * bool(pay and len(offered) > 1)


def learn():
    stock, treated = _read(old.STOCK), _read(SOURCE)
    common = [c for c in treated['cards'] if c['id'] == old.TARGETS[0]][0]
    a = stock['rows'][stock['cards'].index(common)]
    b = treated['rows'][treated['cards'].index(common)]
    if b['events'][-1]['kind'] != 'point' or a['events'][-1]['kind'] != 'point':
        raise ValueError('Learning outcomes may only come from two completed points')
    A, B = (r['placements']['delivered'][0] for r in (a, b))
    signature = lambda v: digest_json([v['far_contact'], v['near_bounce']])
    if signature(A) != signature(B):
        raise ValueError('Conflicting actual arrivals cannot be one paired lesson')
    changed = next(k for k, (u, v) in enumerate(zip(a['actions'], b['actions'])) if u != v)
    anchor = [n for n in a['searches'] if n['tick'] < changed and n['chosen'] is not None][-1]
    value = dict(context=lesson_context(common, a, anchor, changed).tolist(), first_divergence=changed,
                 action_outcomes={'release': reward(a), 'carry': reward(b)}, event_hashes=[digest_json(r['events']) for r in (a,b)],
                 source_sha256={str(p): _hash(p) for p in (old.STOCK, SOURCE)},
                 scope='One completed same-arrival contrasted outcome. No nominal simulation, touch or invented receipt paid either action.')
    ROOT.mkdir(parents=True, exist_ok=True)
    _write(LESSON, value)
    print('actual lesson', value, flush=True)
    return value


class Receipts:
    """Fixed local similarity, learned values from paired legal-and-answered outcomes."""

    def __init__(self, stored):
        self.x = np.asarray(stored['context'])
        self.delta = stored['action_outcomes']['carry'] - stored['action_outcomes']['release']

    def value(self, x):
        difference = (x - self.x) / SCALES
        support = float(np.exp(-.5 * np.dot(difference, difference) / 4.))
        return support, support * self.delta

    def select(self, x):
        support, advantage = self.value(x)
        return support >= .48 and advantage >= .25, support, advantage


class LearnedLease(old.LeaseContinuity):
    def __init__(self, *args, stored, **kwargs):
        super().__init__(*args, **kwargs)
        self.bank = Receipts(stored)

    def begin(self):
        super().begin()
        self.admitted = None

    def step(self, tick, eye, x, q, reference, base):
        ordinary = ContinuePlayer.step(self, tick, eye, x, q, reference, base)
        if x is not None and x[4] > .9:
            self.certified, self.admitted = None, None
        if self.certified is None or x is None or x[4] >= -.9 or x[5] <= .55 or not self.engine.bounced:
            return ordinary
        start, plan, delay, was_bounced = self.certified
        age = tick - start
        end = min(old.LEASE+8, len(plan), int(np.ceil(delay/old.DT))+1)
        if was_bounced or not old.LEASE <= age < end:
            return ordinary
        if self.admitted is None or self.admitted[0] != start:
            context = features(x, q, delay-age*old.DT)
            permit, support, improvement = self.bank.select(context)
            self.admitted = start, permit
            self.diag['learned_lease_opportunities'] += 1
            self.diag['learned_lease_weight'] += support
            self.diag['learned_lease_predicted_gain'] += improvement
        if self.admitted[1]:
            self.diag['renewed_prebounce_ticks'] += 1
            return plan[age]
        return ordinary


def seal(feeds):
    old.benchmark.checked(feeds)
    truth = _read(old.STOCK)
    p = _read(old.benchmark.PLAN)
    rng = np.random.default_rng(SEED)
    if set(PAIR_IDS) & {c['id'] for c in _read(old.benchmark.SOURCE)['cards']}:
        raise ValueError('Test physical release overlaps TT211 full practice')
    old_c = next(c for c in truth['cards'] if c['id'] == old.TARGETS[0])
    base = np.asarray(old.benchmark.full.draw(old_c, 0))
    # Jitter bounce widths and depths in both release families. First-flight speed
    # and brush vary as well. All later receives use the untouched TT243 stream.
    centers = (base, base + [-.16, .09, -.12, -.20], base + [.11, .045, .12, -.22],
               base + [-.31, .060, -.03, -.31])
    distinct = {c[k] for c in p['assessment'] + p['diagnostic'] for k in ('seed', 'reply_seed')}

    def seed():
        n = int(rng.integers(1, 2**30))
        if n in distinct:
            raise ValueError('Unexpected duplicate RNG stream')
        distinct.add(n)
        return n

    cards, targets = [], {}
    for j, (release, center) in enumerate(zip(PAIR_IDS, centers, strict=True)):
        c = dict(build_card(release, 'full', j, seed()), reply_seed=seed(), profile='reach', opening='random')
        aim = center + rng.uniform(-1, 1, 4) * [.034, .035, .085, .075]
        lo, hi = np.asarray(old.benchmark.full.BOUNDS).T
        if np.any(aim < lo) or np.any(aim > hi):
            raise ValueError('Sealed jitter must be legal without clipping')
        cards.append(c)
        targets[c['key']] = aim.tolist()
    document = dict(schema='tt251-one-completed-lease-lesson-neighborhood', seed=SEED,
                    assessment=cards, opening_targets=targets, lesson=_hash(LESSON),
                    policy_sha256=_hash(Path(__file__)), scales=SCALES.tolist(),
                    comparison='Frozen stock vs frozen receipt-gated lease inference, four new preassigned targeted native points. One measured re-used source launch with changed bounce geometry and one different measured launch, both with fresh stream seeds. The deployment sees only public optical flight, encoders and its own old plan and clock. This is an engineered neighborhood screen, not an unfiltered broad holdout.')
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists() and _read(PLAN) != document:
        raise ValueError('Changed TT251 held assignment')
    if not PLAN.exists():
        _write(PLAN, document)
    return document


def play(mode, feeds):
    p = seal(feeds)
    stored = _read(LESSON)
    out = ROOT / (mode+'.json.gz')
    draw = old.benchmark.full.draw

    def selected(c, leg):
        return np.asarray(p['opening_targets'][c['key']]) if leg == 0 else draw(c, leg)

    def loaded(*args, **kwargs):
        return LearnedLease(*args, stored=stored, **kwargs)

    with patch.object(old.benchmark.full, 'draw', selected):
        old.benchmark.evaluate(Namespace(n=len(p['assessment']), mode='frozen', deck='assessment',
                                         cap=240, feeds=feeds, resume=out.exists()),
                               old.benchmark.SOURCE, PLAN, out, 'full',
                               loaded if mode == 'learned' else ContinuePlayer)


def report():
    p = _read(PLAN)
    a, b = [_read(ROOT / (s+'.json.gz')) for s in ('stock','learned')]
    if a['cards'] != b['cards'] or len(a['rows']) != len(b['rows']) or len(a['rows']) != len(p['assessment']):
        raise ValueError('Compare only complete paired points')
    rows = []
    for c, x, y in zip(a['cards'], a['rows'], b['rows'], strict=True):
        def first(row):
            return next(iter(row['placements']['delivered']), None)
        d, e = first(x), first(y)
        if x['memory'] != y['memory']:
            raise ValueError('Frozen comparison changed prior bank')
        for r in (x,y):
            actual = r['placements']['requested'][0]['target']
            if actual != p['opening_targets'][c['key']]:
                raise ValueError('Different first target')
        match = bool(d and e and digest_json([d['far_contact'], d['near_bounce']]) ==
                     digest_json([e['far_contact'], e['near_bounce']]))
        rows.append(dict(card=c, same_first_native=match, stock=x['score']['learner'], learned=y['score']['learner'],
                         first_pay=[bool(d and d['near_landed']), bool(e and e['near_landed'])],
                         far=[x['score']['opponent'], y['score']['opponent']],
                         clock_ticks=y['planner'].get('renewed_prebounce_ticks', 0),
                         opportunities=y['planner'].get('learned_lease_opportunities', 0),
                         support=y['planner'].get('learned_lease_weight', 0.)))
    _write(ROOT / 'results.json', dict(rows=rows, stock=sum(r['stock'] for r in rows),
                                      learned=sum(r['learned'] for r in rows)))
    print(rows, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('learn', 'seal', 'stock', 'learned', 'report'))
    p.add_argument('--feeds', type=Path, default=old.benchmark.FEEDS)
    a = p.parse_args()
    if a.stage == 'learn':
        learn()
        seal(a.feeds)
    elif a.stage == 'seal':
        seal(a.feeds)
    elif a.stage == 'report':
        report()
    else:
        play(a.stage, a.feeds)
