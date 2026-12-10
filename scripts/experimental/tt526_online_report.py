"""Audit actual chronological credits, native paired receives and held retention."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from statistics import median
import numpy as np
from . import tt526_online_return as S
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

OUT=S.ROOT/'results.json'

def validate(d,deck):
    memory=S.Memory();previous_id=None
    for i,r in enumerate(d['rows']):
        if r['id']!=deck['assessment'][i]['id']:raise ValueError('Played a different assignment')
        if S.match.verify_stream(r,deck,i)!=r['returns']:raise ValueError('Wrong consecutive return tally')
        if d['stage']=='practice' and d['role']!='carried':memory=S.Memory()
        if d['stage']=='held' and d['role']=='carried' and previous_id is None:
            memory=S.Memory(_read(S.ROOT/'checkpoint-carried.json')['assessment_table'])
        previous_id=r['id']
        for j,p in enumerate(r['points']):
            if p['stats_in']!=memory.table.tolist():raise ValueError('Point memory does not follow previous public outcome')
            A=sorted((x for x in p['choices'] if x.get('updated',False)),key=lambda x:x['settled'])
            if d['stage']=='held' and A:raise ValueError('Live training entered frozen exam')
            for x in p['choices']:
                if x['credited'] and (x['settled']<x['chosen_t'] or not x['received']):raise ValueError('Credit was not causal')
                if d['stage']=='practice' and d['role']!='stock':
                    expect=S.ticket(i,j,x['receipt'])
                    if x['decision']['ticket']!=expect or expect and x['arm']!=expect:
                        raise ValueError('Exploration did not follow the sealed shared tickets')
            for x in A:memory.reward(x['context'],x['arm'],x['legal'])
            if p['stats_out']!=memory.table.tolist():raise ValueError('A no-feed, unknown, or unissued reward got into the carried table')

def terminal(p):
    e=next((z for z in reversed(p['events']) if z['kind']=='point'),None)
    return e.get('reason','unknown') if e else 'unresolved'

def stats(rows):
    F=Counter();A={a:Counter() for a in S.ARMS};s=[]
    for r in rows:
        s.append(r['returns']);F['points']+=len(r['points'])
        for p in r['points']:
            F['point_without_feed']+=p['offers']==0
            F['official_far_landings']+=p['offers']
            F['cpu_s']+=p['seconds_cpu'];F['controls']+=len(p['actions'])
            events=p['events'];F['physical_seconds']+=events[-1]['time'] if events else 0.
            q=rally_outcomes(events)
            F['legal']+=sum(x['legal'] for x in q)
            F['powered']+=sum(x['powered'] for x in q)
            F['legal_winners']+=sum(x['won_on_return'] for x in q)
            F['actual_unanswered_paid']+=sum(x['legal'] and not x['powered'] for x in q)
            if p['reason']=='arm_fault':
                k=terminal(p);end=p['placements']['delivered'][-1]
                F[f'fault:{k}']+=1;F['touched_arm_fault']+=bool(end['near_contact'])
            for x in p['choices']:
                L=A[S.ARMS[x['arm']]];L['selected']+=1;L['official_credited']+=x['credited'];L['received']+=x['received']
                L['actual_legal']+=bool(x['legal']);L['powered']+=x['powered'];L['actual_wins']+=x['win_on_return']
                L['material_actual']+=x['credited'] and x['changed_controls']>0
                L['issued_distinct_controls']+=len(x['signed_actuation'])
                exp=x['decision']['behavior']=='explore'
                L['forced_exploration']+=exp
                L['forced_credited']+=exp and x['credited']
                L['forced_legal']+=exp and bool(x['legal'])
                L['greedy_credited']+=not exp and x['credited']
                L['greedy_legal']+=not exp and bool(x['legal'])
                L['exploited']+=x['arm']>0 and x['decision']['behavior']=='greedy'
                if x['credited'] and not x['legal']:L['touched_fault']+=x.get('postgame_contact',False)
    score=dict(F,scores=s,median=float(median(s)) if s else None,zeros=s.count(0),at_least_5=sum(i>=5 for i in s),
               at_least_10=sum(i>=10 for i in s),best=max(s,default=0),streams=len(s))
    return dict(streaks=score,arms={k:dict(v) for k,v in A.items()})

def strict_pairs(left,right):
    structure=[];common=Counter();play_time=0.;earlier=0
    for a,b in zip(left,right,strict=True):
        start=play_time;count_changed=earlier;row=dict(id=a['id'],scores=[a['returns'],b['returns']],shared=[])
        for n,(x,y) in enumerate(zip(a['points'],b['points'])):
            ox=rally_outcomes(x['events']);oy=rally_outcomes(y['events'])
            if x['card']!=y['card'] or x['shot']!=y['shot']:raise ValueError('Openings are not matched assignments')
            for j,(l,r) in enumerate(zip(x['placements']['delivered'],y['placements']['delivered'])):
                if not l['near_bounce'] or not r['near_bounce']:continue
                q=S.old.origin.arrival(x['events'],l);p=S.old.origin.arrival(y['events'],r)
                t=int(l['far_contact']['step'])
                if q!=p or x['actions'][:t+1]!=y['actions'][:t+1]:continue
                c0=next((z for z in x['choices'] if z['receipt']==j+1),None)
                c1=next((z for z in y['choices'] if z['receipt']==j+1),None)
                base=ox[j];alt=oy[j]
                z=dict(n=n,receive=j+1,exact_incoming=q,legal=[base['legal'],alt['legal']],
                       powered=[base['powered'],alt['powered']],
                       physical_touch=[bool(l['near_contact']),bool(r['near_contact'])],
                       card_id=x['card']['id'],arm=None if c1 is None else S.ARMS[c1['arm']],
                       chosen_t=None if c1 is None else c1['chosen_t'],
                       clock_since_course_start_s=None if c1 is None else start+c1['settled']/60. if c1['settled'] is not None else None,
                       actual_material=False if not c1 else c1['changed_controls']>0,
                       changed_received_through_target=count_changed+sum(z['receipt']<=j+1 and z['credited'] and z['changed_controls']>0
                                                                        for z in y['choices']))
                if c0 and c1 and c0['decision']['behavior']=='explore' and c1['decision']['behavior']=='explore':
                    z['same_explore']=c0['arm']==c1['arm']
                row['shared'].append(z)
                common[f'{int(base["legal"])}→{int(alt["legal"])}']+=1
                common['identical_opening']+=j==0 and n==0
                common['new_powered']+=not base['legal'] and alt['powered']
                common['paid_loss']+=base['legal'] and not alt['legal']
            for zz in y['events'][-1:]:start+=zz['time']
            count_changed+=sum(z['credited'] and z['changed_controls']>0 for z in y['choices'])
        for q in b['points']:
            for e in q['events'][-1:]:play_time+=e['time']
            earlier+=sum(z['credited'] and z['changed_controls']>0 for z in q['choices'])
        structure.append(row)
    delta=[r['scores'][1]-r['scores'][0] for r in structure]
    new=[z for r in structure for z in r['shared'] if not z['legal'][0] and z['powered'][1] and z['actual_material']]
    spoils=[z for r in structure for z in r['shared'] if z['legal'][0] and not z['legal'][1]]
    return dict(score_delta=delta,better=sum(v>0 for v in delta),worse=sum(v<0 for v in delta),ties=delta.count(0),
        paired_average=float(np.mean(delta)) if delta else None,common=dict(common),actual_changed_new_power=new,
        loss_cases=spoils,first_verified_new_power=new[0] if new else None,rows=structure)

def report():
    p=S.seal();result=dict(protocol=_hash(S.PLAN),stages={},pairs={})
    for stage,deck in p['decks'].items():
        D={}
        for role in (('stock','reset','carried') if stage=='practice' else ('stock','carried')):
            file=S.role_file(stage,role);d=_read(file)
            if len(d['rows'])!=S.N[stage] or not all(x['complete'] for x in d['rows']):
                raise ValueError('Missing assigned complete physical streaks')
            validate(d,deck);D[role]=d['rows']
        stage_stats={k:dict(overall=stats(x),compact=stats(x[::2]),lateral=stats(x[1::2])) for k,x in D.items()}
        if stage=='practice':
            for k,x in D.items():
                stage_stats[k].update(early=stats(x[:8]),late=stats(x[8:]))
        else:
            stage_stats['reset_by_initial_zero_exploitation']=stage_stats['stock']
        result['stages'][stage]=stage_stats
        experiment={k:strict_pairs(D['stock'],v) for k,v in D.items() if k!='stock'}
        if stage=='practice':experiment['carried_vs_reset']=strict_pairs(D['reset'],D['carried'])
        result['pairs'][stage]=experiment
    checkpoint=_read(S.ROOT/'checkpoint-carried.json')
    model=S.Memory(checkpoint['assessment_table'])
    result['checkpoint_decisions']=[dict(context=i,decision=S.ARMS[model.choice(i,0)[0]],values=model.values(i).tolist()) for i in range(3)]
    trial=result['stages']['held'];test=result['pairs']['held']['carried']
    sb,sc=(trial[k]['overall']['streaks'] for k in ('stock','carried'))
    result['default_recommendation']=bool(sc['median']>sb['median'] and sc['zeros']<=sb['zeros']
        and len(test['actual_changed_new_power'])>len(test['loss_cases']))
    _write(OUT,S.C.servo.util.normalize(result));return result

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.parse_args();report()
