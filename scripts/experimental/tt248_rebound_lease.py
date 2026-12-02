"""Trace a rising rim miss and test continuity of an already authorized stroke."""

from argparse import ArgumentParser, Namespace
from contextlib import closing
from pathlib import Path
from time import process_time

import numpy as np

from . import tt243_full_table as benchmark
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BladeIK
from .tt31_ready import centered
from .tt33_joint import FAR_COMMAND, resources
from .tt38_joint_mpc import DT, LEASE
from .tt4_transfer_trial import _hash, _read, _write
from .tt120_native_continuation import ContinuePlayer
from .tt169_contact_finish import public_impulse
from .tt203_public_effect import detect

ROOT = Path('artifacts/tt248_rebound_lease')
PLAN = ROOT / 'protocol.json'
STOCK = benchmark.ROOT / 'full.json.gz'
SHORT = Path('artifacts/tt189_short_exposure/drills.json.gz')
OPEN = Path('artifacts/tt211_open_short_scaffold/live.json.gz')
LONG = Path('artifacts/tt216_long_online_course/live.json.gz')
TARGETS = (11886, 12257)
CONTRAST = ((SHORT, 43, 0), (SHORT, 114, 2), (OPEN, 4, 6))


def separation(row, touch):
    return next((e for e in row['events'] if e['kind'] == 'separation' and
                 e.get('collider') == 'learner_racket' and e['time'] >= touch['time']), None)


def native_support():
    output = []
    for source in (SHORT, OPEN, LONG):
        d = _read(source)
        counts = [(leg['near_contact']['incoming'][2], bool(leg['near_landed']))
                  for row in d['rows'] for leg in row['placements']['delivered']
                  if leg['near_contact'] and separation(row, leg['near_contact']) is not None]
        output.append(dict(file=str(source), sha256=_hash(source), games=len(d['rows']), contacts=len(counts),
                           max_rise_mps=max(v for v, _ in counts),
                           paid_rising_015=sum(paid for v, paid in counts if v >= .15),
                           failed_rising_015=sum(not paid for v, paid in counts if v >= .15),
                           paid_rising_10=sum(paid for v, paid in counts if v >= 1.),
                           failed_rising_10=sum(not paid for v, paid in counts if v >= 1.)))
    return output


def optic_receipt(build, ready, card, row, leg):
    """Replay actual actions. Never use a native hit timestamp to fit the optical kink."""
    arrival = row['placements']['delivered'][leg]
    public, encoders, issued = [], [], []
    # The archived reception ordinal only limits which segment of a historical tape is
    # photographed. Its referee timestamps do not inform the fit or live intervention.
    begin = arrival['far_contact']['time']
    with centered(ready), closing(build()) as arena:
        arena.launch(row['shot'], card=card)
        arena.partner.reset(seed=card['seed'])
        camera, rig, stride, low, high = resources(arena)
        blade = BladeIK(arena)
        ref = np.asarray(ready).copy()
        with closing(camera):
            for tick, cmd in enumerate(row['actions']):
                now = tick * DT
                if begin <= now <= begin + 1.50:
                    q = arena.joints.copy()
                    p = detect(camera.capture(), rig)
                    if p is not None:
                        public.append((now, p))
                    encoders.append((now, q))
                    issued.append((tick, cmd, ref.tolist()))
                arena.exchange(cmd, FAR_COMMAND)
                ref = np.clip(ref + stride * np.asarray(cmd), low, high)
        signature = digest_json(arena.events)
        if signature != digest_json(row['events']):
            raise ValueError(f"RGB audit changed physical tape for {card['id']}")

    onset = None
    for j in range(3, len(public)):
        t, p = public[j]
        previous, p0 = public[j - 3]
        if .035 < t - previous < .11 and p[1] < -.73 and p[2] > .81 and (p[1] - p0[1]) / (t-previous) < -1.1:
            onset = t
            break
    optical = public_impulse(public, [(t, blade.pose(q[:5])[0]) for t, q in encoders],
                             onset) if onset is not None else None
    if optical:
        tick = round(optical['time'] / DT)
        q = next(q for t, q in encoders if round(t / DT) == tick)
        p, normal = blade.pose(q[:5])
        rel = np.asarray(optical['center']) - p
        optical.update(blade_center=p.tolist(), blade_normal=normal.tolist(),
                       observed_radial_m=float(np.linalg.norm(rel - normal * (rel @ normal))),
                       observed_forward_impulse_mps=float(optical['outgoing'][1] - optical['incoming'][1]),
                       issued_near_kink=[v for v in issued if tick-6 <= v[0] <= tick+3])
    touch = arrival['near_contact']
    return dict(id=card['id'], leg=leg, paid=arrival['near_landed'], event_sha256=signature,
                signed_observed=optical, rgb_track=[[t, p.tolist()] for t, p in public],
                diagnostic_native=dict(touch=touch, separation=separation(row, touch)))


def seal(feeds):
    benchmark.checked(feeds)
    d = _read(STOCK)
    cases = [next(c for c in d['cards'] if c['id'] == ident) for ident in TARGETS]
    src = [STOCK, SHORT, OPEN, LONG, benchmark.PLAN, benchmark.SOURCE, Path(__file__)]
    p = dict(schema='tt248-rebound-lease-continuity', assessment=cases,
             sources={str(f): _hash(f) for f in src},
             hypothesis='A pre-rebound authorized movement is dropped at its five-tick lease despite an imminent strike. On a trusted steep ascending post-rebound flight, retain its original bounded tail through the predicted strike if no newer legal branch takes over. Diagnostic hold, not a trained correction.',
             exposure='Exact issued controls and a write-only 60 Hz stereo archive for the post-outcome kink fit. No private hit time, release ID, practice echo or future live trajectory can select an issued command.',
             authority='Only ticks 6 through ceil(original contact ETA)+1, at most 8 extra controls. Require current optical inward vy < −.9 and rising vz > .55, known optical bounce. No newly authorized branch is altered. Compare real legal score, not touch.')
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists() and _read(PLAN) != p:
        raise ValueError('TT248 protocol changed')
    if not PLAN.exists():
        _write(PLAN, p)
    return p


class LeaseContinuity(ContinuePlayer):
    def begin(self):
        super().begin()
        self.certified = None

    def search(self, tick, x, q, reference, base):
        first = len(self.notes)
        super().search(tick, x, q, reference, base)
        if len(self.notes) > first:
            note = self.notes[-1]
            if note['chosen'] is not None:
                self.certified = ((tick, self.best.copy(), note['contact_delay_s'], note['bounced'])
                                  if note['robust'] else None)

    def step(self, tick, eye, x, q, reference, base):
        ordinary = super().step(tick, eye, x, q, reference, base)
        if x is not None and x[4] > .9:
            self.certified = None
        if self.certified is None or x is None or x[4] >= -.9 or x[5] <= .55 or not self.engine.bounced:
            return ordinary
        start, plan, delay, was_bounced = self.certified
        age = tick - start
        end = min(LEASE + 8, len(plan), int(np.ceil(delay / DT)) + 1)
        if was_bounced or not LEASE <= age < end:
            return ordinary
        self.diag['renewed_prebounce_ticks'] += 1
        return plan[age]


def observe(feeds):
    p = seal(feeds)
    t = process_time()
    evidence = []
    d = _read(STOCK)
    for c in p['assessment']:
        i = d['cards'].index(c)
        evidence.append(optic_receipt(benchmark.GAME_PROFILE['full'], d['ready'], c, d['rows'][i], 0))
        print('camera full', c['id'], bool(evidence[-1]['signed_observed']), flush=True)
    for source, i, leg in CONTRAST:
        d = _read(source)
        c = d['cards'][i]
        evidence.append(optic_receipt(benchmark.GAME_PROFILE['reach'], d['ready'], c, d['rows'][i], leg))
        print('camera practice', c['id'], leg, bool(evidence[-1]['signed_observed']), flush=True)
    _write(ROOT / 'observed.json.gz', dict(plan=_hash(PLAN), support=native_support(), evidence=evidence,
                                          cpu_s=process_time()-t))


def play(feeds):
    p = seal(feeds)
    out = ROOT / 'held-tail.json.gz'
    benchmark.evaluate(Namespace(n=len(p['assessment']), mode='frozen', deck='assessment', cap=240,
                                 feeds=feeds, resume=out.exists()), benchmark.SOURCE, PLAN, out,
                       'full', LeaseContinuity)


def report():
    src, tested = [_read(p) for p in (STOCK, ROOT / 'held-tail.json.gz')]
    groups = []
    for card, b in zip(tested['cards'], tested['rows'], strict=True):
        a = src['rows'][src['cards'].index(card)]
        l0, l1 = [r['placements']['delivered'][0] for r in (a, b)]
        matched = all(digest_json(l0[k]) == digest_json(l1[k]) for k in ('far_contact', 'near_bounce'))
        d = next((k for k, (u, v) in enumerate(zip(a['actions'], b['actions'])) if u != v), None)
        if not matched or a['memory'] != b['memory']:
            raise ValueError('Receiver hold had different incoming flight or memory')
        groups.append(dict(id=card['id'], same_native_first_offer=matched, before=a['score']['learner'],
                           after=b['score']['learner'], first_paid=[l0['near_landed'], l1['near_landed']],
                           first_touch=[bool(l0['near_contact']), bool(l1['near_contact'])],
                           rival=[a['score']['opponent'], b['score']['opponent']], first_changed_tick=d,
                           renewed_ticks=b['planner'].get('renewed_prebounce_ticks', 0),
                           terminal=[a['events'][-1].get('reason'), b['events'][-1].get('reason')]))
    r = dict(arms=groups, prospective_transfer=False)
    _write(ROOT / 'results.json', r)
    print(r, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('seal', 'observe', 'play', 'report'))
    p.add_argument('--feeds', type=Path, default=benchmark.FEEDS)
    a = p.parse_args()
    {'seal': seal, 'observe': observe, 'play': play, 'report': lambda _: report()}[a.stage](a.feeds)
