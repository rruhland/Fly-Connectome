"""Read out actual lower and upper ball histories with a shared game clock."""
from collections import Counter

import numpy as np

from . import tt381_joint_height_opponent as t
from .tt356_surprise_report import first_diff
from .tt4_transfer_trial import _hash,_read,_write

h=t.h


def ledger(card,r):
    pos=r['placements']; taken={q['leg']:q for q in pos['delivered']}; requested=pos['requested'];by={};counts=Counter()
    observed={x['leg']:x['tt381'] for x in r['tt278']}; eligible_times=set(); assessed=[]
    for i,q in enumerate(requested):
        j=q['leg']; o=taken.get(j); mode=r['tt381']['invitations'][i]['mode']; c=by.setdefault(mode,Counter())
        follow=('opening' if j==0 else 'later')
        c['requested']+=1;c[follow+'_requested']+=1
        right=requested[i+1]['time_s'] if i+1<len(requested) else float('inf')
        own=[e['time'] for e in r['events'] if e['kind']=='legal_return' and e['side']==1 and q['time_s']<=e['time']<right]
        eligible_times.update(own)
        eligible=bool(own); c['eligible']+=eligible
        answer=dict(leg=j,invitation=mode,eligible_legal_feed=eligible,actual_delivered=bool(o),
                    far_selected_slot=q.get('selected_index'),far_selected_sector=q.get('selected_sector'))
        if o is None:
            c['far_failure_on_legal_feed' if eligible else 'no_legal_feed']+=1
            assessed.append(answer);continue
        if not eligible:raise ValueError('A real far delivery did not follow the verified received feed')
        truth=observed[j]; native_paid=bool(o['near_landed']); touched=o['near_contact'] is not None
        powered=bool(native_paid and j+1 in taken); selected_special=bool(mode!='ordinary' and q['selected_index'] is not None and q['selected_index']<3)
        crossed_lower=bool(truth['lower_full_timed']); crossed_upper=bool(truth['upper_timed']);
        lower=bool(crossed_lower or truth['actual_deep_lower_contact']); upper=bool(crossed_upper or truth['actual_upper_contact'])
        label='paid' if native_paid else 'touch_fault' if touched else 'censored' if r['tt287']['normal_cap'] and j==max(taken) else 'untouched'
        for k,v in dict(scored_offers=True,selected_special_slot=selected_special,paid=native_paid,paid_and_powered=powered,
                        far_original_fallback=mode!='ordinary' and not selected_special,middle_lower_strict_path=crossed_lower,
                        upper_strict_timed_patch=crossed_upper,full_lower_or_true_contact=lower,upper_or_true_contact=upper,
                        physical_lower_contact=truth['actual_deep_lower_contact'],physical_upper_contact=truth['actual_upper_contact'],
                        physically_effective_special_invitation=selected_special and (lower if mode=='lower' else upper),
                        contact_censors_lower_depth=truth['actual_contact_before_end_of_deep_slab']).items():
            c[k]+=v
            c[f'{follow}_{k}']+=v
        if label!='paid':c[label]+=1
        answer.update(dict(**truth,lower_or_contact=lower,upper_or_contact=upper,actual_paid=native_paid,actual_powered_answer=powered,
                           actual_near_result=label,far_struck_after_commit=q['commit_time_s'] is not None and
                           q['commit_time_s']<o['far_contact']['time'],selected_special=selected_special))
        if not answer['far_struck_after_commit']:raise ValueError('Far plan was not fixed before actual powered movement')
        assessed.append(answer)
    unassigned=[e for e in r['events'] if e['kind']=='legal_return' and e['side']==1 and e['time'] not in eligible_times]
    for a in by.values():counts.update(a)
    if (set(observed)!=set(taken) or counts['scored_offers']!=len(taken) or counts['paid']!=r['score']['learner']
        or h.old.base.native.audit(r['events'],opening_side=1)!=r['score']):
        raise ValueError('Dropped a physical ball or native score')
    later=[v for v in assessed if v['leg']>0 and v['actual_delivered']]
    def dual(a,b,require_invites=False):
        first=[v['leg'] for v in later if v[a] and (not require_invites or v['invitation']=='lower' and v['selected_special'])]
        second=[v['leg'] for v in later if v[b] and (not require_invites or v['invitation']=='upper' and v['selected_special'])]
        return dict(lower=first,upper=second,different_physical_receipts=any(i!=j for i in first for j in second))
    return dict(id=card['id'],score=[r['score']['learner'],r['score']['opponent']],native_end=r['tt287'],
                seconds=r['tt243']['native_game_s'],cpu_s=r['runtime_cpu_s'],all=counts,by_invitation=by,
                legal_feed_not_assigned_to_far_request=unassigned,observations=assessed,
                actual_same_game_strict_paths=dual('lower_full_timed','upper_timed'),
                actual_same_game_path_or_hit=dual('lower_or_contact','upper_or_contact'),
                actually_enacted_specials_same_point=dual('lower_or_contact','upper_or_contact',True))


def summary(rows):
    counts=Counter(); profile={};scores=[r['score'][0] for r in rows]
    for r in rows:
        counts.update(r['all'])
        for k,v in r['by_invitation'].items():profile.setdefault(k,Counter()).update(v)
    return dict(own=scores,far=[x['score'][1] for x in rows],total=np.sum([x['score'] for x in rows],axis=0).tolist(),
                median=float(np.median(scores)),at_least_five=sum(s>=5 for s in scores),
                cpu_s=sum(r['cpu_s'] for r in rows),native_s=sum(r['seconds'] for r in rows),
                all=dict(counts),invitations={k:dict(v) for k,v in profile.items()},rows=rows,
                strict_coexisting=[r['id'] for r in rows if r['actual_same_game_strict_paths']['different_physical_receipts']],
                physical_path_or_contact_coexisting=[r['id'] for r in rows if r['actual_same_game_path_or_hit']['different_physical_receipts']],
                enacted_specials_coexisting=[r['id'] for r in rows if r['actually_enacted_specials_same_point']['different_physical_receipts']])


def commissioning():
    p=t.seal(); receipt=_read(t.ROOT/'commission.json'); profile={};by_feed={}
    for c0 in p['causal_commission']:
        i=c0['id']; outcomes={}
        for role in t.ROLES:
            q=t.ROOT/f'commission-{i}-{role}.json.gz'
            if _hash(q)!=receipt['sources'][f'{i}-{role}']:raise ValueError('The physically commissioned feed changed')
            r=_read(q); a=r['target_native'] or {};outcomes[role]=dict(eligible=r['prior_legal_feed'],delivered=r['legal_delivery'],
                strictly_lower=bool(a.get('lower_full_timed')),timed_upper=bool(a.get('upper_timed')),
                fallback=(r['request'] or {}).get('selected_index'),physical_end=next((e for e in reversed(r['events'])
                                       if e['kind']=='point'),None),cpu=r['cpu_s'])
            stats=profile.setdefault(role,Counter())
            for q in r['all_solver_attempts']:
                for option in q['portfolio_checks']:
                    if role!='ordinary' and option['rank']>=3:continue
                    stats['options_considered']+=1
                    for k in ('windows','verified','isolated_legal_bounces','same_sector_geometry','qualified','accepted'):
                        stats[k]+=option[k]
        by_feed[str(i)]=outcomes
    out=dict(receipt=receipt,actual_by_feed=by_feed,planning_stages={k:dict(v) for k,v in profile.items()})
    _write(t.ROOT/'commission-diagnostics.json',out)
    return out


def report():
    p=t.seal();c=commissioning();doc={};ex={}; hashes={}
    if not c['receipt']['advance']:
        _write(t.ROOT/'results.json',dict(protocol=_hash(t.PLAN),commissioning=c,active='unopened: incompatibility'))
        return None
    for role in ('ordinary','mixed'):
        f=t.ROOT/f'{role}.json.gz';d=h.finished(f,t.N); doc[role]=d
        source=_read(t.SOURCE)['rows'][-1]['memory']['after']
        if d['mode']!='frozen' or d['carry_sha256']!=_hash(t.SOURCE) or d['cards']!=p['full_active']['assessment']:
            raise ValueError('Different fixed near policy or releases')
        with np.load(t.G.weights(t.SOURCE)) as a,np.load(t.G.weights(f)) as b:
            if any(not np.array_equal(a[k],b[k]) for k in ('states','goals','tags')):raise ValueError('Unexpected learning')
        if any(r['memory']!={'before':source,'after':source} for r in d['rows']):raise ValueError('Changed frozen near memory')
        ex[role]=summary([ledger(c,x) for c,x in zip(d['cards'],d['rows'],strict=True)])
        hashes[role]=dict(tape=_hash(f),weights=_hash(t.G.weights(f)))
    point_pairs=[]
    for x,y in zip(doc['ordinary']['rows'],doc['mixed']['rows'],strict=True):
        opening=lambda d: next((o for o in d['placements']['delivered'] if o['leg']==0),None)
        a,b=opening(x),opening(y); first=first_diff(x,y)
        exact=bool(a and b and h.arrival(x['events'],a)==h.arrival(y['events'],b) and a['near_contact']==b['near_contact']
                   and a['near_landed']==b['near_landed']) if a or b else True
        if not exact:raise ValueError('Mixed law did not keep the untouched original stock opening')
        point_pairs.append(dict(id=x['shot']['id'],exact_opening_received_and_result=exact,first_actor_difference=first,
                                opening_existed=bool(a),scores=[d['score']['learner'] for d in (x,y)]))
    summary0=dict(protocol=_hash(t.PLAN),actual_commissioning=c,full_active=ex,tape_identity=hashes,pairs=point_pairs,
                  paired_difference=t.G.paired_delta([q['scores'][1]-q['scores'][0] for q in point_pairs]),
                  physically_demonstrated_coexistence=bool(ex['mixed']['strict_coexisting']))
    _write(t.ROOT/'results.json',summary0)
    print('TT381 active',[(k,v['total'],v['median'],v['strict_coexisting'],v['enacted_specials_coexisting']) for k,v in ex.items()],flush=True)
    return summary0


if __name__=='__main__':
    from argparse import ArgumentParser
    cli=ArgumentParser(description=__doc__);cli.add_argument('phase',choices=('commission','all'))
    (commissioning if cli.parse_args().phase=='commission' else report)()
