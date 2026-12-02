"""Read complete wider-game opponent ledgers, without simulating or selecting games."""
from collections import Counter, defaultdict
from pathlib import Path

from . import tt272_reachable_coverage as geometry, tt273_cell_opponent as op
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import TABLE_TOP

ROOT = Path('artifacts/tt298_far_exposure')
ROLES = {
    '278': ('tt278_fresh_cell_transfer', ('before','after')),
    '287': ('tt287_ordinary_cell_learning', ('before','after')),
    '291': ('tt291_full_memory_course', ('origin','before','after')),
    '294': ('tt294_earned_retention', ('held-fifo','held-age_random','held-coverage')),
}
PRACTICE = (('287','live'),('291','live'))


def labels(k):
    x,z = k[:2]
    flags=[]
    if z>=25:
        flags.append('high')
    if x<=-4 or x>=3:
        flags.append('outer')
    if z<20:
        flags.append('low')
    return ['all',*(flags or ['other'])]


def stage(trials, selected, rank):
    if not trials:
        if selected is not None and selected < rank:
            return 'untested_after_earlier_commit'
        if selected is None and rank < 3:
            return 'untested_no_timed_window_or_planning'
        return 'untested_other'
    if any(p['accepted'] for p in trials):
        return 'accepted_in_a_plan'
    if not any(p['windows'] for p in trials):
        return 'no_timed_far_window'
    if not any(p['verified'] for p in trials):
        return 'no_mechanical_trajectory_verified'
    if not any(p['isolated_legal_bounces'] for p in trials):
        return 'no_verified_legal_bounce'
    if not any(p['same_sector_geometry'] for p in trials):
        return 'legal_bounce_but_no_cell_certificate'
    return 'cell_certificate_but_no_committed_candidate'


def fingerprint(row, offer):
    b,far=offer['near_bounce'],offer['far_contact']
    sep=next(e for e in row['events'] if e.get('collider')=='rival_racket' and e['kind']=='separation'
             and far['time']<=e['time']<=b['time'])
    return digest_json([far,sep,b])


def visit(family, role, doc):
    requests=[]; options=[]; cases=[]
    cards=doc['cards'][:len(doc['rows'])] if (family,role) in PRACTICE else doc['cards']
    for card,row in zip(cards,doc['rows'],strict=True):
        i=card['id']; offers={r['leg']:r for r in row['placements']['delivered']}
        if i!=row['shot']['id']:
            raise ValueError('Actual point does not match fixed assignment')
        observed={g['leg']:g for g in row['tt278']}; p=row['placements']['requested']
        if len(offers)!=row['score']['opponent'] or set(offers)!=set(observed):
            raise ValueError('Lost physical incoming')
        if sum(o['near_landed'] for o in offers.values())!=row['score']['learner']:
            raise ValueError('Native return mismatch')
        phases=defaultdict(list)
        for plan in row['tt243']['far_plan']:
            for check in plan['portfolio_checks']:
                phases[plan['leg'],check['rank']].append(check)
        for q in p:
            leg=q['leg']; selected=q['selected_index']; o=offers.get(leg); g=observed.get(leg)
            deadline=p[leg+1]['time_s'] if leg+1<len(p) else float('inf')
            fed=any(e['kind']=='legal_return' and e['side']==1 and q['time_s']<=e['time']<deadline for e in row['events'])
            if o and (g['selection']['rank']!=selected or q['commit_time_s']>=o['far_contact']['time'] or not fed):
                raise ValueError('Invalid qualification/selection chronology')
            selected_opt=next((k for k in q['portfolio'] if k['rank']==selected),None)
            dob=dict(course=family,role=role,release=i,leg=leg,kind='opening' if leg==0 else 'later',
                     first=q['portfolio'][0]['stratum'],portfolio=digest_json(q['portfolio']),
                     feed=fed,far_delivery=o is not None,
                     actual_identity=fingerprint(row,o) if o else None,
                     actual_far_input=digest_json([q[k] for k in ('observed_ball','observed_incoming','observed_spin','carriage')]),
                     selected='none' if not selected_opt else 'cell' if 'cell' in selected_opt else 'fallback_'+selected_opt['sector'],
                     outcome='no_legal_feed' if not fed else 'far_failed' if not o else
                         'paid' if o['near_landed'] else 'touch_fault' if o['near_contact'] else 'no_touch',
                     actual_contact_xyz=(o['near_contact'] or {}).get('ball') if o else None,
                     selected_cell=selected_opt.get('cell') if selected_opt else None,
                     exact_selected=g['exact_new_cell']['state'] if g and g['exact_new_cell'] else None,
                     timed_shells=sorted({tuple(w['cell']) for w in g['all_independent_cells']}) if g else [])
            requests.append(dob)
            for option in q['portfolio']:
                trials=phases[leg,option['rank']]; picked=selected==option['rank']
                if option.get('cell') is None:
                    key='fallback_'+option['sector']
                    region=[]
                else:
                    key=option['stratum']; region=labels(option['cell'])
                result=dict(course=family,role=role,release=i,leg=leg,kind=dob['kind'],option=key,rank=option['rank'],
                    cell=option.get('cell'),regions=region,tested=bool(trials),tested_calls=len(trials),
                    stage=stage(trials,selected,option['rank']),selected=picked,delivered=bool(picked and o),
                    actual_exact_selected=bool(picked and dob['exact_selected']),
                    any_isolated_legal_bounce=any(t['isolated_legal_bounces'] for t in trials),
                    any_cell_geometry=any(t['same_sector_geometry'] for t in trials),
                    legal_feed=fed)
                if not trials:
                    offered_plans=[t for (j,_),batch in phases.items() if j==leg for t in batch]
                    if selected is not None and selected<option['rank']:
                        result['skip_cause']='earlier_commit'
                    elif not offered_plans:
                        result['skip_cause']='no_plan_invocation'
                    elif not any(t['windows'] for t in offered_plans):
                        result['skip_cause']='no_timed_far_window'
                    else:
                        result['skip_cause']='other'
                options.append(result)
            if dob['exact_selected'] and 'high' in labels(dob['selected_cell']):
                cases.append(dict(course=family,role=role,release=i,leg=leg,cell=dob['selected_cell'],
                    native_bounce=o['near_bounce']['location'],witness=dob['exact_selected'],outcome=dob['outcome'],
                    actual_contact_xyz=dob['actual_contact_xyz'],pre_touch=g['pre_touch']))
    return requests,options,cases


def candidate_counts(options):
    c=Counter(drawn=len(options)); reasons=Counter(); stages=Counter(); cells=defaultdict(set)
    for o in options:
        stages[o['stage']]+=1
        c['tested']+=o['tested']; c['test_calls']+=o['tested_calls']; c['had_isolated_legal_bounce']+=o['any_isolated_legal_bounce']
        c['selected']+=o['selected']; c['delivered']+=o['delivered']; c['exact_selected_timed_path']+=o['actual_exact_selected']
        c['strict_candidate_geometry']+=o['any_cell_geometry']; c['tested_not_selected']+=o['tested'] and not o['selected']
        if 'skip_cause' in o:
            reasons[o['skip_cause']]+=1
        if o['cell']:
            q=tuple(o['cell']); cells['drawn'].add(q)
            if o['actual_exact_selected']:
                cells['exact_delivered'].add(q)
    return dict(counts=dict(c),excluded=dict(reasons),best_test_stage=dict(stages),
                cell_counts={k:dict(depth_aware=len(s),projected=len({a[:2] for a in s}),cells=sorted(s)) for k,s in cells.items()})


def exposure(reqs):
    c=Counter(q['outcome'] for q in reqs); c['requests']=len(reqs)
    legal=[q for q in reqs if q['far_delivery']]; c['legal_deliveries']=len(legal); c['legal_feeds']=sum(q['feed'] for q in reqs)
    selected=Counter((q['first'],q['selected']) for q in legal)
    cells=defaultdict(set)
    for q in legal:
        for k in q['timed_shells']:
            cells[k[:2]].add((q['release'],q['leg'],q['actual_identity']))
    return dict(counts=dict(c), by_requested_stratum_and_real_selection=[[*k,v] for k,v in sorted(selected.items())],
        first_strata=dict(Counter(q['first'] for q in reqs)),
        actual_timed_cells_projected=len(cells),
        no_independent_timed_cell=sum(not o['timed_shells'] for o in legal),
        fallback_deliveries=sum(o['selected'].startswith('fallback_') for o in legal),
        exact_high_selected=sum(q['exact_selected'] is not None and 'high' in labels(q['selected_cell']) for q in legal),
        actual_witnessed_by_region=[dict(region=name, outcomes=dict(Counter(o['outcome'] for o in legal
             if any(name in labels(k) for k in o['timed_shells'])))) for name in ('high','outer','low','other')],
        most_frequent_actual_timed_xz=[[list(k),len(v),len({i for i,_,_ in v})] for k,v in
            sorted(cells.items(),key=lambda item:(-len(item[1]),item[0]))[:8]])


def repeated(requests):
    groups=defaultdict(list)
    for o in requests:
        groups[o['course'],o['release'],o['leg']].append(o)
    result={}
    for name in ('opening','later'):
        all_groups=[s for s in groups.values() if s[0]['kind']==name]
        repeat=[v for v in all_groups if len(v)>1]; both_fed=[v for v in repeat if sum(q['far_delivery'] for q in v)>1]
        c=Counter(role_requests=sum(map(len,all_groups)),unique_release_leg_groups=len(all_groups),
                  repeated_across_roles=len(repeat),repeated_with_two_or_more_deliveries=len(both_fed),
                  repeated_exact_assignment=sum(len({q['portfolio'] for q in v})==1 for v in repeat),
                  repeated_exact_far_input=sum(len({q['actual_far_input'] for q in v})==1 for v in repeat),
                  exact_incoming_when_multiple_deliveries=sum(len({q['actual_identity'] for q in v if q['far_delivery']})==1 for v in both_fed),
                  distinct_legal_native_ids=len({q['actual_identity'] for v in all_groups for q in v if q['far_delivery']}),
                  legal_role_deliveries=sum(q['far_delivery'] for v in all_groups for q in v))
        result[name]=dict(c)
    return result


def run():
    all_requests=[]; all_options=[]; high=[]; sources={}; per={}; practice={}
    for family,(directory,roles) in ROLES.items():
        for role in roles+tuple(r for f,r in PRACTICE if f==family):
            path=Path('artifacts')/directory/f'{role}.json.gz'; sources[str(path)]=_hash(path)
            a,b,c=visit(family,role,_read(path))
            if (family,role) in PRACTICE:
                practice[directory+'/'+role]=dict(exposure=exposure(a),high=candidate_counts([q for q in b if 'high' in q['regions']]))
                continue
            per[directory+'/'+role]=dict(exposure=exposure(a),
                   high=candidate_counts([q for q in b if 'high' in q['regions']]),
                   outer=candidate_counts([q for q in b if 'outer' in q['regions']]))
            all_requests.extend(a); all_options.extend(b); high.extend(c)
    target=op.atlas(); ds=defaultdict(set)
    for key,p in geometry.calibration():
        ds[op.cell(p)[:2]].add(key)
    support={k for k,src in ds.items() if len(src)>=2}
    attainable={k[:2] for k in target.records}; proposed={k[:2] for cells in target.strata.values() for k in cells}
    physical={k[:2] for o in all_requests for k in o['timed_shells']}
    projected_sets={k:dict(n=len(v),overlap_with_sampled_stock=len(v&support),cells=sorted(v)) for k,v in
                   dict(sampled_stock=support,independent_TT273_witness_ledger=attainable,TT273_target_proposal_bins=proposed,
                        any_actual_independent_timed_crossing=physical).items()}
    option_stats=defaultdict(dict)
    for phase in ('all','opening','later'):
        allowed=[q for q in all_options if phase=='all' or q['kind']==phase]
        for band in ('all','high','outer','low','other'):
            option_stats[phase][band]=candidate_counts([q for q in allowed if band in q['regions']])
        for stratum in op.STRATA:
            option_stats[phase]['stratum_'+stratum]=candidate_counts([q for q in allowed if q['option']==stratum])
    result=dict(source_sha256=sources, reached_cells=projected_sets, held_per_file=per, practice_separate=practice,
        option_flow=dict(option_stats), repeated_release_legs=repeated(all_requests), pool={phase:exposure(
            [q for q in all_requests if phase=='all' or q['kind']==phase]) for phase in ('all','opening','later')},
        high_actual=high, high_untried=[q for q in all_options if 'high' in q['regions'] and not q['tested']],
        approximate_receive_rank_height_cap_m=TABLE_TOP+.42)
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(ROOT/'results.json',result)
    print(result['repeated_release_legs'],flush=True)
    print({k:v['n'] for k,v in projected_sets.items()},flush=True)
    for phase,q in result['pool'].items():
        print(phase,q['counts'],q['first_strata'],q['fallback_deliveries'],q['actual_witnessed_by_region'],flush=True)
    print(result['option_flow']['all']['high']['excluded'],flush=True)


if __name__=='__main__':
    run()
