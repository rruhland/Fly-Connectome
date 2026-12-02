"""Qualification of real TT256 far deliveries, with a stationary unchanged stock arm."""

import argparse
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import process_time

import numpy as np

from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt29_rally_physics import measured_launches
from .tt31_curriculum import card, opening_candidates
from .tt31_ready import centered
from .tt253_native_bounce import kernel
from .tt256_reachable_opponent import ATLAS, BOUNDS, FIELDS, ROOT, PROFILE, Atlas, arena, draw, load_atlas

FEEDS = Path('/tmp/tt25-rallies.json')
PLAN, OUTPUT = ROOT / 'qualification-protocol.json', ROOT / 'qualification.json.gz'
SEED, COUNT = 256021226, 12


def seal(path):
    shots = measured_launches(path)
    atlas = _read(ATLAS)
    # The original measurement envelope selects feasible feeds towards the far
    # player, with no potential delivery previews or candidate ranking.
    denied = set(atlas['source_releases'])
    eligible = [s['id'] for s in opening_candidates(shots) if s['id'] not in denied][:256]
    rng = np.random.default_rng(SEED)
    cards = [dict(card(int(i), 'full', j, int(rng.integers(1, 2 ** 30))),
                  opening='random', profile='reach', reply_seed=int(rng.integers(1, 2 ** 30)))
             for j, i in enumerate(rng.choice(eligible, COUNT, replace=False))]
    doc = dict(schema=PROFILE, atlas_sha256=_hash(ATLAS), feeds_sha256=_hash(path),
               cards=cards, shots=[shots[c['id']] for c in cards], fields=FIELDS, bounds=BOUNDS,
               seed=SEED, compiled_native_bounce=kernel() is not None,
               note='One stationary mechanical qualification point per independent measured feed and draw. '
                    'No policy, favorable outcome selection, resets inside points, or placement retries beyond same-request planning. '
                    'These are not learning games or a success estimate for the arm.')
    if PLAN.exists() and digest_json(_read(PLAN)) != digest_json(doc):
        raise ValueError('A different measured feed, atlas or roster was already assigned')
    _write(PLAN, doc)
    return doc


def point(a, atlas, card, shot):
    a.launch(shot, card=card)
    a.partner.reset(seed=card['seed'])
    trace = []
    original = a._contacts

    def record(incoming):
        original(incoming)
        trace.append([float(a.data.time), *a.ball, *a.velocity, *a.spin])

    a._contacts = record
    controls = 0
    cpu = process_time()
    try:
        u, v = np.zeros(a.action_size), np.zeros(5)
        while not (a.terminated or a.truncated):
            a.exchange(u, v)
            controls += 1
    finally:
        a._contacts = original
    r = a.point_placements()
    assert len(r['requested']) >= len(r['delivered'])
    for i, req in enumerate(r['requested']):
        assert req['target'] == list(draw(card, i)) and req['draw'] == PROFILE
    before_departure = np.asarray(trace)
    legs = []
    for delivery in r['delivered']:
        hit = delivery['near_contact']
        departure = next(e for e in a.events if e['kind'] == 'separation' and e['collider'] == 'rival_racket'
                         and e['time'] > delivery['far_contact']['time'])
        ball_knots = before_departure[(before_departure[:, 0] >= delivery['near_bounce']['time']) &
                           (before_departure[:, 0] < (hit['time'] if hit else np.inf))].copy()
        ball_knots[:, 0] -= departure['time']
        g = atlas.screen(ball_knots, timing=False)
        t = atlas.screen(ball_knots)
        previous = [q for q in a.partner.reports if q.get('reach_certificate')
                    and q['time_s'] < delivery['far_contact']['time']]
        planned = previous[-1]['reach_certificate'] if previous else None
        same = None
        if planned:
            witness = atlas.rows[planned['support_index']]
            one = Atlas(dict(schema=PROFILE, ball_radius_m=atlas.ball_radius,
                             blade_half_thickness_m=atlas.thickness, blade_radius_m=.076,
                             witnesses=[witness]))
            same = one.screen(ball_knots)
        legs.append(dict(leg=delivery['leg'], actual_geometry=g, actual_phase_supported=t,
                         planned_same_witness=same, observed_stock_contact=hit,
                         near_contact_censored=bool(hit and t is None),
                         predicted_bounce_error_m=(float(np.linalg.norm(np.asarray(delivery['near_bounce']['location'])
                                                      - planned['predicted_bounce'])) if planned else None),
                         search_path=ball_knots.tolist()))
    reports = a.partner.reports
    chosen = [p for p in reports if p.get('reach_certificate')]
    return dict(card=card, score=audit(a.events, opening_side=1), controls=controls,
                placements=r, events=a.events, events_sha256=digest_json(a.events),
                planner=reports, chosen_plans=len(chosen), contacts=legs,
                terminal=a.reason, measured_cpu_s=process_time() - cpu)


def run(path):
    p = seal(path)
    adoc, atlas = _read(ATLAS), load_atlas()
    rows = []
    with centered(adoc['ready']), closing(arena()) as a:
        for c, s in zip(p['cards'], p['shots'], strict=True):
            row = point(a, atlas, c, s)
            rows.append(row)
            print(c['id'], row['chosen_plans'], len(row['contacts']), row['terminal'],
                  [q['actual_phase_supported'] is not None for q in row['contacts']], flush=True)
    counts = Counter()
    for r in rows:
        counts['draws'] += len(r['placements']['requested'])
        counts['plans'] += r['chosen_plans']
        for c in r['contacts']:
            counts['legal_incoming'] += 1
            counts['actual_geometric_support'] += c['actual_geometry'] is not None
            counts['actual_phase_support'] += c['actual_phase_supported'] is not None
            counts['same_predicted_witness'] += c['planned_same_witness'] is not None
            counts['native_contact_censored'] += c['near_contact_censored']
            counts['untouched_without_timed_evidence'] += not (c['actual_phase_supported'] or c['near_contact_censored'])
    _write(OUTPUT, dict(schema=PROFILE, protocol_sha256=_hash(PLAN), atlas_sha256=_hash(ATLAS),
                        cards=p['cards'], rows=rows, counts=dict(counts),
                        process_cpu_s=sum(r['measured_cpu_s'] for r in rows)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('seal', 'run'))
    parser.add_argument('--feeds', type=Path, default=FEEDS)
    args = parser.parse_args()
    (seal if args.stage == 'seal' else run)(args.feeds)
