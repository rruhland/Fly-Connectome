"""Commission TT261 on fixed, independently aimed stationary native points."""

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
from . import tt261_sector_opponent as s

ROOT = s.ROOT
PLAN, OUTPUT = ROOT / 'protocol.json', ROOT / 'stationary.json.gz'
SEED, COUNT = 261021226, 4
PRE_TT256 = Path('artifacts/tt256_stock_reachable/qualification-protocol.json')
TT257_PLAN = Path('artifacts/tt257_bound_games/protocol.json')
FEEDS = Path('/tmp/tt25-rallies.json')


def seal(path):
    shots = measured_launches(path)
    preceding = _read(s.INNER)
    prior = _read(TT257_PLAN)
    exclude = set(preceding['source_releases']) | {r['id'] for r in _read(PRE_TT256)['cards']}
    exclude |= {r['id'] for k in ('practice', 'assessment') for r in prior[k]}
    newcomers = [shot['id'] for shot in opening_candidates(shots) if shot['id'] not in exclude][:256]
    rng = np.random.default_rng(SEED)
    cards = []
    for release in rng.choice(newcomers, COUNT, replace=False):
        for sec in s.SECTORS:
            i = len(cards)
            seed = int(rng.integers(1, 2**30))
            cards.append(dict(card(int(release), 'full', i, seed), commission_sector=sec,
                              opening='random', profile='reach', reply_seed=int(rng.integers(1, 2**30))))
    registry = s.atlas()
    doc = dict(schema=s.PROFILE, cards=cards, shots=[shots[c['id']] for c in cards], seeds=SEED,
        atlas_sha256=_hash(s.INNER), sweep_receipt_sha256=_hash(s.ROUTES), opponent_sha256=_hash(Path(s.__file__)),
        ready=preceding['ready'], feeds_sha256=_hash(path),
        weights=dict(zip(s.SECTORS,s.WEIGHTS,strict=True)), bounds=s.BOUNDS,
        support={k:len({r['program'] for r in v[0]}) for k,v in registry.sectors.items()},
        anchors={k:len(v) for k,v in registry.anchors.items()},
        method='Four outcome-blind native release assignments paired across all five sectors. Each draw is independent within its forced commissioning sector. At later receptions the same regular mixed law applies with no replacement. Record every naturally finished point and maintain the unaltered static stock arm, ordinary native powered opponent, and referee. This is engineering commissioning, not a moving learner score or a uniform coverage estimate.')
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists() and digest_json(doc) != digest_json(_read(PLAN)):
        raise ValueError('Changed a sealed TT261 assignment or artifact')
    _write(PLAN,doc)
    return doc


def point(a, assignment, shot):
    a.launch(shot,card=assignment)
    a.partner.reset(seed=assignment['seed'])
    contacts = a._contacts
    trace, controls = [], []

    def capture(incoming):
        contacts(incoming)
        trace.append([float(a.data.time), *a.ball, *a.velocity, *a.spin])

    a._contacts = capture
    t = process_time()
    try:
        u = np.zeros(a.action_size)
        while not(a.terminated or a.truncated):
            a.exchange(u,np.zeros(5))
            controls.append(u.tolist())
    finally:
        a._contacts = contacts
    placements, events = a.point_placements(), a.events
    sec = assignment['commission_sector']
    for j, req in enumerate(placements['requested']):
        assert req['target'] == list(s.draw(assignment,j)) and req['sector'] == s.sector_for(assignment,j)
    support, measured = s.atlas(), []
    for j, delivery in enumerate(placements['delivered']):
        bor = delivery['near_bounce']; touch = delivery['near_contact']
        far = delivery['far_contact']['time']
        sep = next(e for e in events if e['kind']=='separation' and e.get('collider')=='rival_racket'
                   and far <= e['time'] <= bor['time'])
        req = placements['requested'][j]
        knots = np.asarray([r for r in trace if r[0]>=bor['time'] and (touch is None or r[0]<touch['time'])]).reshape(-1,10)
        knots[:,0] -= sep['time']
        choice = next((p for p in reversed(a.partner.reports) if p.get('reach_certificate') is not None
                       and req['time_s']<=p['time_s']<far), None)
        plan = choice['reach_certificate'] if choice else None
        assert np.allclose(knots[0,1:4],bor['ball'],atol=1e-8,rtol=0.)
        actual = support.screen(knots,req['sector'],req['target'])
        actual_geometry = support.screen(knots,req['sector'],timing=False)
        same = support.screen(knots,req['sector'],req['target'],witness_index=plan['support_index']) if plan else None
        fault = actual is None and touch is None
        measured.append(dict(leg=j, sector=req['sector'], requested=req['target'], planned=plan,
            geometry=actual_geometry, supported=actual, verified_same_patch=same is not None if req['sector']!='core' else None,
            touch_censored=bool(actual is None and touch), unresolved=fault,
            bounce_error_m=float(np.linalg.norm(np.asarray(bor['location'])-plan['predicted_bounce'])) if plan else None,
            search_path=knots.tolist()))
    return dict(card=assignment,sector=sec,shots=shot,placements=placements,trace=measured,events=events,
                events_sha256=digest_json(events),planner=a.partner.reports,terminal=a.reason,
                score=audit(events,opening_side=1),actions=controls,cpu_s=process_time()-t)


def summarize(rows):
    result = {}
    for sec in s.SECTORS:
        selected = [r for r in rows if r['sector']==sec]
        opens = [r['trace'][0] for r in selected if r['trace']]
        notes = [q for r in selected for q in r['planner'] if q['sector']==sec]
        xs = np.asarray([r['supported']['state'][1:7] for r in opens if r['supported']])
        result[sec] = dict(assigned=len(selected),actual_legal_openings=len(opens),
            qualified_openings=sum(r['supported'] is not None for r in opens),
            same_patch=sum(r['verified_same_patch'] is True for r in opens),
            touch_censored=sum(r['touch_censored'] for r in opens),
            untouched_unresolved=sum(r['unresolved'] for r in opens),
            terminal=dict(Counter(r['terminal'] for r in selected)),
            native_first_bounce_candidates=sum(x['native_first_bounce_candidates'] for x in notes),
            native_same_sector_geometries=sum(x['same_sector_geometry_candidates'] for x in notes),
            supported_minmax=np.stack([xs.min(axis=0),xs.max(axis=0)]).tolist() if len(xs) else None)
    return result


def run(path):
    p = seal(path)
    rows = []
    with centered(p['ready']), closing(s.arena()) as a:
        for c, shot in zip(p['cards'],p['shots'],strict=True):
            r = point(a,c,shot)
            rows.append(r)
            print(c['id'],r['sector'],r['terminal'],len(r['trace']),bool(r['trace'] and r['trace'][0]['supported']),flush=True)
    _write(OUTPUT,dict(plan_sha256=_hash(PLAN),summary=summarize(rows),rows=rows,cpu_s=sum(r['cpu_s'] for r in rows)))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','run'))
    p.add_argument('--feeds',type=Path,default=FEEDS)
    arg=p.parse_args()
    (seal if arg.stage=='seal' else run)(arg.feeds)
