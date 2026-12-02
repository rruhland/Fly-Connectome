"""Pair the fixed-request and reactive stocks on native stationary commissioning."""

import argparse
from collections import Counter, defaultdict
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
from . import tt261_sector_commission as fixed
from . import tt261_sector_opponent as sectors
from . import tt263_reactive_opponent as reactive

ROOT = reactive.ROOT
PLAN, OUT = ROOT/'protocol.json', ROOT/'stationary.json.gz'
SEED, N = 263021226, 12


def seal(feeds):
    source = _read(fixed.PLAN)
    measured = measured_launches(feeds)
    denied = {c['id'] for c in source['cards']} | set(_read(sectors.INNER)['source_releases'])
    for path in (fixed.PRE_TT256, fixed.TT257_PLAN, fixed.ROOT/'refined-protocol.json'):
        d = _read(path)
        denied |= {c['id'] for k in ('cards','fresh','old','assessment','practice') for c in d.get(k,[])}
    pool = [s['id'] for s in opening_candidates(measured) if s['id'] not in denied][:256]
    rng = np.random.default_rng(SEED)
    fresh = [dict(card(int(i),'full',j,int(rng.integers(1,2**30))),opening='random',profile='reach',
                  reply_seed=int(rng.integers(1,2**30))) for j,i in enumerate(rng.choice(pool,N,replace=False))]
    paired = source['cards']
    for c in paired:
        if reactive.draw(c,0) != list(sectors.draw(c,0)):
            raise ValueError('Paired first request differs')
    p = dict(profile=reactive.PROFILE, weights=dict(zip(reactive.SECTORS,reactive.WEIGHTS,strict=True)),
             paired=paired,fresh=fresh, ready=source['ready'],
             shots={str(c['id']):measured[c['id']] for c in [*paired,*fresh]},
             code=_hash(Path(reactive.__file__)), first_fixed_protocol=_hash(fixed.PLAN),
             first_fixed_data=_hash(fixed.OUTPUT), first_fixed_code=_hash(Path(sectors.__file__)),
             atlas=_hash(reactive.ATLAS),routes=_hash(reactive.ROUTES),feeds=_hash(feeds),
             note='All twenty same measured TT261 stationary assignments keep first goals, then '
                  'twelve release-disjoint naturally weighted portfolios. This is a no-learner physical delivery '
                  'commission, with all native faults and near interception censors retained.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and digest_json(p)!=digest_json(_read(PLAN)):
        raise ValueError('A new commissioning assignment cannot overwrite a sealed one')
    _write(PLAN,p)
    return p


def capture(a,c,shot,*,tape=None):
    a.launch(shot,card=c)
    a.partner.reset(seed=c['seed'])
    original = a._contacts
    knots = defaultdict(list)

    def observe(incoming):
        prior = a._last_hitter == -1 and a._received_bounce
        index = a.rival_returns
        original(incoming)
        if prior or (a._last_hitter == -1 and a._received_bounce):
            j = index if prior else a.rival_returns
            knots[j].append([float(a.data.time),*a.ball,*a.velocity,*a.spin])

    a._contacts = observe
    t = process_time()
    actions = []
    try:
        u, far = np.zeros(a.action_size), np.zeros(5)
        if tape is None:
            while not (a.terminated or a.truncated):
                a.exchange(u,far)
                actions.append(u.tolist())
        else:
            for u in tape:
                a.exchange(u,far)
                actions.append(list(u))
    finally:
        a._contacts = original
    plant = a.point_placements()
    reports = a.partner.reports
    rows = []
    for j,r in enumerate(plant['requested']):
        order = reactive.portfolio(c,j)
        if r['portfolio'] != order or r['target'] != order[0]['target'] or r['sector'] != order[0]['sector']:
            raise ValueError('Original request portfolio changed')
        option = order[r['selected_index']] if r['selected_index'] is not None else None
        if option and (option['sector'] != r['selected_sector'] or option['target'] != r['selected_target']):
            raise ValueError('Actual attempted aim differs from selected first feasible option')
        search = [p for p in reports if p['leg']==j]
        accepted = [p for p in search if p.get('reach_certificate')]
        if option and (not accepted or any(p['selected_index']!=option['rank'] for p in accepted)):
            raise ValueError('Selection changed after commitment')
        expected_time = plant['requested'][j+1]['time_s'] if j+1 < len(plant['requested']) else np.inf
        events = [e for e in a.events if r['time_s'] <= e['time'] < expected_time]
        legal_feed = any(e['kind']=='legal_return' and e['side']==1 for e in events)
        outgoing_contact = next((e for e in events if e['kind']=='contact' and e['side']==-1),None)
        if outgoing_contact and r['commit_time_s'] is not None and r['commit_time_s']>=outgoing_contact['time']:
            raise ValueError('Selected only after releasing the ball')
        offer = plant['delivered'][j] if j<len(plant['delivered']) else None
        result = dict(leg=j, first=r['sector'], selected=r['selected_sector'], rank=r['selected_index'],
                      legal_feed=legal_feed, physical_far_contact=outgoing_contact, legal_delivery=offer is not None,
                      searches=[dict(q,time_s=p['time_s'],stage=p['stage'],locked=p['selected_previously'])
                                for p in search for q in p['portfolio_checks']])
        if offer:
            b, hit = offer['near_bounce'], offer['near_contact']
            sep = next(e for e in events if e['kind']=='separation' and e.get('collider')=='rival_racket'
                       and outgoing_contact['time'] <= e['time'] <= b['time'])
            path = np.array(knots[j+1],dtype=float).reshape(-1,10)
            if hit is not None:
                path = path[path[:,0]<hit['time']-1e-9]
            path[:,0] -= sep['time']
            selected = r['selected_sector']
            target = r['selected_target']
            if chosen := next((p for p in reversed(accepted) if p['time_s']<outgoing_contact['time']), None):
                evidence = chosen['reach_certificate']
            else:
                evidence = None
            actual = reactive.atlas().screen(path,selected) if selected is not None else None
            exact = reactive.atlas().screen(path,selected,target) if selected is not None else None
            actual_kind = selected if actual else 'contact_censored' if hit else 'unresolved'
            result.update(native_hit=hit, actual_sector=actual_kind,actual_physical_support=actual,
                          actual_exact_target=exact, predicted=evidence, search_path=path.tolist())
        rows.append(result)
    if sum(r['legal_delivery'] for r in rows)!=a.rival_returns:
        raise ValueError('Physical reply miscount')
    return dict(card=c,actions=actions,events=a.events,events_sha256=digest_json(a.events),replies=rows,
                placements=plant,far_plan=reports,terminal=a.reason,cpu_s=process_time()-t,
                score=audit(a.events,opening_side=1))


def summarize(rows):
    replies = [p for r in rows for p in r['replies']]
    received = [p for p in replies if p['legal_delivery']]
    proposal_matrix, realized, diversity = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    candidates = defaultdict(Counter)
    eligible_selection_matrix = defaultdict(Counter)
    for r in replies:
        proposal_matrix[r['first']][r['selected'] or 'none'] += 1
        if r['legal_feed']:
            eligible_selection_matrix[r['first']][r['selected'] or 'none'] += 1
        for q in r['searches']:
            candidates[q['sector']]['tries'] += 1
            candidates[q['sector']]['failed'] += not q['accepted']
            candidates[q['sector']]['empty_far_window'] += q['windows']==0
            candidates[q['sector']]['prior_commitment_refresh'] += q.get('locked', False)
        if r['legal_delivery']:
            realized[r['first']][r['actual_sector']] += 1
            if r['actual_physical_support']:
                diversity[r['actual_sector']].append(r['actual_physical_support']['state'][1:4])
    support = {s:len(v) for s,v in diversity.items()}
    probability = np.asarray(list(support.values())) / max(1,sum(support.values()))
    boxes = {k:dict(n=len(v), min_m=np.min(v,axis=0).tolist(),max_m=np.max(v,axis=0).tolist(),
                    grid_xz_10cm=len({tuple(np.floor(np.asarray(q)[[0,2]]/.10)) for q in v}))
             for k,v in diversity.items()}
    return dict(games=len(rows),requests=len(replies),legal_feed=sum(r['legal_feed'] for r in replies),
                legal_deliveries=len(received), failures_after_legal_feed=sum(r['legal_feed'] and not r['legal_delivery'] for r in replies),
                games_with_legal_opening=sum(bool(r['replies'] and r['replies'][0]['legal_delivery']) for r in rows),
                first_choices=dict(Counter(r['first'] for r in replies)),selected=dict(Counter(r['selected'] or 'none' for r in replies)),
                selected_alternatives=sum(r['rank'] is not None and r['rank']>0 for r in replies),
                legal_alternatives=sum(r['rank'] is not None and r['rank']>0 for r in received),
                first_to_selected={k:dict(v) for k,v in proposal_matrix.items()},
                first_to_realized={k:dict(v) for k,v in realized.items()},
                first_to_selected_after_legal_feed={k:dict(v) for k,v in eligible_selection_matrix.items()},
                actual_support=support, actual_bounds=boxes,
                actual_exact_targets=sum(bool(r['actual_exact_target']) for r in received),
                selected_by_accepted_legal=dict(Counter(r['selected'] or 'none' for r in received)),
                actual_uncertainty=dict(Counter(r['actual_sector'] for r in received if not r['actual_physical_support'])),
                diversity_effective_sectors=float(np.exp(-(probability*np.log(probability)).sum())) if support else 0.,
                candidate_checks={k:dict(v) for k,v in candidates.items()})


def run(feeds):
    p = seal(feeds)
    rows = {}
    with centered(p['ready']), closing(reactive.arena()) as a:
        for group in ('paired','fresh'):
            rows[group] = []
            for c in p[group]:
                r = capture(a,c,p['shots'][str(c['id'])]); rows[group].append(r)
                first = r['replies'][0] if r['replies'] else {}
                print(group,c['id'],first.get('first'),first.get('selected'),first.get('legal_delivery'),r['terminal'],flush=True)
    baseline = _read(fixed.OUTPUT)['rows']
    by_key = {r['card']['key']:r for r in baseline}
    comparison = []
    for r in rows['paired']:
        source = by_key[r['card']['key']]
        first = next(iter(r['replies']),{})
        comparison.append(dict(id=r['card']['id'],sector=first.get('first'),plan=first.get('selected'),actual=first.get('actual_sector'),
            fixed_legal=bool(source['trace']),reactive_legal=bool(first.get('legal_delivery')),
            exact_original_native_events=digest_json(source['events'])==digest_json(r['events'])))
    _write(OUT,dict(plan=_hash(PLAN),rows=rows,paired_comparison=comparison,
                    summary={k:summarize(v) for k,v in rows.items()}))

def report():
    d = _read(OUT)
    if d['plan'] != _hash(PLAN):
        raise ValueError('Stationary source does not match the sealed protocol')
    primary = {r['card']['key']:r for r in _read(fixed.OUTPUT)['rows']}
    for r,c in zip(d['rows']['paired'],d['paired_comparison'],strict=True):
        c['exact_original_native_events'] = digest_json(r['events']) == digest_json(primary[r['card']['key']]['events'])
    d['summary'] = {k:summarize(v) for k,v in d['rows'].items()}
    _write(OUT,d)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','run','report'))
    p.add_argument('--feeds',type=Path,default=fixed.FEEDS)
    v=p.parse_args()
    if v.stage == 'report':
        report()
    else:
        (seal if v.stage=='seal' else run)(v.feeds)
