"""Report actual TT475 acquisition without conflating visible height with legal play."""
from collections import Counter

import numpy as np

from . import tt475_impact_policy as t, tt475_impulse_learning as learn
from .tt435_effect_report import pair
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes


def last_rule(events):
    return next(x for x in reversed(events) if x['kind'] in ('point', 'timeout', 'let'))


def actual_departure(game, leg):
    events=game['events']; point=last_rule(events); receipts=game['placements']['delivered']
    h=receipts[leg]['near_contact']; outcome=rally_outcomes(events)[leg]
    z=dict(paid=outcome['legal'], powered=outcome['powered'], won_on_return=outcome['won_on_return'],
           touched=h is not None, terminal=point['kind'], fault=None if outcome['legal'] else point.get('reason'),
           exit_velocity=None, contact_ball=None, contact_offset=None)
    if h is not None:
        until=receipts[leg+1]['far_contact']['time'] if leg+1<len(receipts) else point['time']
        departure=next((v for v in events if v['kind']=='separation' and v.get('collider')=='learner_racket'
                        and h['time']<v['time']<=until),None)
        z['contact_ball']=h['ball']; z['contact_offset']=(np.asarray(h['location'])-h['racket']).tolist()
        if departure is not None:z['exit_velocity']=departure['velocity']
    return z


def summarize_scores(rows):
    counts=Counter(); own=[]; far=[]
    for r in rows:
        g=r['row'];E=g['events'];P=g['placements'];R=rally_outcomes(E);D=P['delivered'];end=last_rule(E)
        if len(D)!=g['far'] or len(R)!=g['far'] or sum(z['legal'] for z in R)!=g['own']:
            raise ValueError('Completed game does not match actual scored returns')
        if any(z['reward'] is None for z in R):raise ValueError('No dropped unresolved receipt')
        own.append(g['own']); far.append(g['far']); counts['ends_'+end['kind']]+=1
        counts.update(dict(playable_opening=bool(D),opening_legal=bool(R and R[0]['legal']),
                           opening_fault=bool(R and not R[0]['legal']),own_return=sum(z['legal'] for z in R),
                      powered_return=sum(z['powered'] for z in R),winning_return=sum(z['won_on_return'] for z in R),
                      no_opening=not D,touched_fault=sum(not z['legal'] and bool(d['near_contact']) for z,d in zip(R,D)),
                      untouched=sum(not z['legal'] and not d['near_contact'] for z,d in zip(R,D)),
                      controlled_ticks=len(g['impulse']),point_activated=bool(g['impulse']),
                      observed_arm_fault=sum(not z['legal'] for z in R)))
        for z in R:
            if z['legal'] and not z['powered']:counts['actual_unanswered_legal']+=1
        delivered={w['leg'] for w in D}
        for j,w in enumerate(P['requested']):
            if w['leg'] in delivered:continue
            boundary=P['requested'][j+1]['time_s'] if j+1<len(P['requested']) else float('inf')
            return_offer=any(v['kind']=='legal_return' and v['side']==1 and w['time_s']<=v['time']<boundary for v in E)
            if return_offer:counts['unanswered_request_with_legal_arm_feed']+=1
            elif w['leg']>0:counts['later_request_without_legal_arm_feed']+=1
    return dict(own=own,far=far,median=float(np.median(own)),zero=sum(z==0 for z in own),
                five=sum(z>=5 for z in own),ten=sum(z>=10 for z in own),
                cpu_s=sum(r['cpu_s'] for r in rows),counts=dict(counts))


def run():
    base=_read(t.BASELINE);actual=_read(t.ACTUAL);model=learn.derive();A=_read(learn.GRADED)
    cuts=_read(t.CASES);lookup={r['id']:r['row'] for r in base['rows']}
    exact=0;rows=[];G={k:Counter() for k in t.KINDS};optical_pairs=[];V=Counter();net_paired=[]
    for card,effects in zip(cuts['cases'],actual['rows'],strict=True):
        i=card['id'];j=card['leg'];tick=card['tick'];base_look=lookup[i]
        if effects['case']!=card:raise ValueError('Cut does not match the frozen native enrollment')
        parent=actual_departure(base_look,j);subs=[];g=G[card['classification']]
        if bool(parent['paid'])!=bool(card['earned']):raise ValueError('Baseline scored credit differs')
        for r in effects['branches']:
            q=r['game'];m=actual_departure(q,j); h=q['placements']['delivered'][j]
            if q['actions'][:tick]!=base_look['actions'][:tick] or t.raw_policy.prior.arrival(q['events'],h)!=card['arrival']:
                raise ValueError('Native input/prefix changed before the signed motor action')
            exact+=1; H=r['outgoing']['crossings'][1]; v=m['exit_velocity']; state=m['fault']
            g.update(dict(actual_branches=1, changed=r['changed'], scored=m['paid'], answered=m['powered'],
                          winning=m['won_on_return'], survived_paid=parent['paid'] and m['paid'],
                          new_legal=not parent['paid'] and m['paid'],new_powered=not parent['paid'] and m['powered'],
                          lost_paid=parent['paid'] and not m['paid'],turned_visibly=r['outgoing']['status']=='observed_outward',
                          far_image_plane=H is not None, touched=m['touched'], native_positive_y=v is not None and v[1]>0.))
            if state is not None:g['fault_'+state]+=1
            if m['terminal']!='point':g['not_completed_native_point']+=1
            a=dict(direction=r['direction'],signed=r['sign'],**m,outgoing=r['outgoing'],height=H[2] if H else None,
                   optical_quality=learn.quality(r['outgoing']),own=q['own'],far=q['far'],controlled_clocks=len(q['impulse']))
            subs.append(a)
        for n,(L,R) in enumerate(zip(subs[::2],subs[1::2],strict=True)):
            if L['height'] is not None and R['height'] is not None:
                dv=R['height']-L['height'];optical_pairs.append(abs(dv));g['paired_height']+=1
                if L['paid']!=R['paid']:
                    net_paired.append((i,n,float(dv),R['paid']));V['paired_legal_rank']+=bool((dv>0)==R['paid'])
            if L['exit_velocity'] is not None and R['exit_velocity'] is not None:
                d=np.abs(np.array(L['exit_velocity'])-np.array(R['exit_velocity']));V['signed_native_pair']+=1
                V['median_audit_motion_pairs']+=int(d[1]>.50 or d[2]>.50)
        rows.append(dict(id=i,leg=j,kind=card['classification'],base=parent,base_outgoing=card['baseline_departs'],variants=subs))
    q=[r['signed_body'] for r in A['rows']];d=[r['actual_signed_delta'] for r in q];body={}
    for h in (4,8):
        v=np.array([w['translation_m'] for a in q for w in a['distinct_body'] if w['clocks']==h]);
        body[str(h)]=dict(visible_pairs=len(v),median_absolute_mm=np.median(1000.*abs(v),axis=0).tolist() if len(v) else None)
    out=dict(assignment=_hash(t.PLAN),update=_hash(learn.PIN),baseline=_hash(t.BASELINE),cuts=_hash(t.CASES),
             actual=_hash(t.ACTUAL),policy=_hash(t.MODEL),gain_releases=model['positive_cases'],
             baseline_point_scores=summarize_scores(base['rows']),exact_incoming=exact,case_groups={k:dict(v) for k,v in G.items()},
             paired_height_median_abs_m=float(np.median(optical_pairs)) if optical_pairs else None,paired_height_n=len(optical_pairs),
             live_command_delta_median=float(np.median(d)),actual_signed_body=body,physical_cpu_s=sum(z['cpu_s'] for z in actual['rows']),
             gated_sense=bool(model['requires_physical_retest']),held_played=learn.EXAM.exists(),native_diagnostic_only=dict(V),
             actual_optical_height_legal_flips=net_paired,rows=rows)
    loc=t.ROOT/'acquisition-report.json';_write(loc,out)
    print({k:v for k,v in out.items() if k not in ('rows','baseline_point_scores')});return out


def held(save=True):
    if not learn.EXAM.exists():return None
    p=t.seal(); board=_read(learn.EXAM); plan=p['rounds']['transfer']['assessment'];ids=[c['id'] for c in plan]
    if board['plan']!=_hash(t.PLAN) or board['model']!=_hash(t.MODEL):raise ValueError('Wrong held deployment')
    if not _read(t.ROOT/'training-results.json')['advance']:raise ValueError('Opened held receipts before motor gate')
    roles={k:[r for r in board['rows'] if r['role']==k] for k in ('base','learned')}
    if any([r['id'] for r in A]!=ids for A in roles.values()):raise ValueError('All originally assigned held points are required')
    physical={k:summarize_scores([dict(row=r['game'],cpu_s=r['cpu_s']) for r in A]) for k,A in roles.items()}
    score=pair(*([[{**r['game'],'id':r['id']} for r in A] for A in roles.values()]))
    by_role={k:{r['id']:r['game'] for r in A} for k,A in roles.items()}
    for z in score['rows']:
        z['exposure']=next(c['exposure'] for c in plan if c['id']==z['id'])
        for q in z['same_receipts']:
            q['outgoing_native_diagnostic']={k:actual_departure(A[z['id']],q['leg']) for k,A in by_role.items()}
    split={}
    for k,A in roles.items():
        split[k]={}
        for width in ('compact','lateral'):
            rows=[r['game'] for r,c in zip(A,plan,strict=True) if c['exposure']==width]
            balls=[z for g in rows for z in g['placements']['delivered']]; start=[z for z in balls if z['leg']==0]; E=[]
            for z in balls:
                if z['receive_line'] is not None:E.append(z['receive_line']['xyz'])
            E=np.asarray(E)
            split[k][width]=dict(own=[r['own'] for r in rows],covered=len(E),deliveries=len(balls),opening=len(start),
                                 incoming_xz_min=E.min(0)[[0,2]].tolist() if len(E) else None,
                                 incoming_xz_max=E.max(0)[[0,2]].tolist() if len(E) else None)
    result=dict(plan=_hash(t.PLAN),tape=_hash(learn.EXAM),policy=_hash(t.MODEL),physical=physical,paired=score,coverage=split)
    if save:
        _write(t.ROOT/'held-independent-audit.json',result)
        print('TT475 final',physical,score['actual_exact'],flush=True)
    return result


def reporting_profile(game):
    """Keep a non-scoring native separation suffix after the official point."""
    s=summarize_scores([dict(row=game,cpu_s=game['cpu_s'])]);c=s['counts']
    return dict(delivered=game['far'],paid=c['own_return'],powered=c['powered_return'],touched_fault=c['touched_fault'],
                untouched=c['untouched'],opened=c['playable_opening'],opening_paid=c['opening_legal'],
                opening_fault=c['opening_fault'], no_feed=c['no_opening'],
                eligible_far_fail=c.get('unanswered_request_with_legal_arm_feed',0),
                later_request_without_legal_arm_feed=c.get('later_request_without_legal_arm_feed',0))


def verify_and_play(cores):
    from unittest.mock import patch
    from . import tt446_late_report as old_report
    with patch.object(old_report,'profile',reporting_profile):
        learn.play(cores,'held')
    return held()


if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser(description=__doc__);p.add_argument('--held',action='store_true')
    p.add_argument('--play-held',action='store_true');p.add_argument('--cores',nargs='+',type=int,default=[1,4]);p=p.parse_args()
    if p.play_held:verify_and_play(p.cores)
    elif p.held:held()
    else:run()
