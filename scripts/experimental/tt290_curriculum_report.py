"""Compare whole-game retention and native transitions under paired curricula."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import tt290_interleaved_curriculum as design
from .tt290_resume import checked
from .tt19_view_full_game import digest_json
from .tt111_course_report import paired_delta
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import load_rows, identical
from .tt258_matched_receives import arrival


OUT=design.ROOT/'results.json'
VERIFY=design.ROOT/'held-native-witness.json'
NORMAL=design.normal
PANELS={'entrance':NORMAL.ROOT/'before.json.gz','ordinary_exit':NORMAL.ROOT/'after.json.gz','mixed_exit':design.HELD}


def box_outer(place, proof):
    sector=(proof['selection'] or {}).get('sector')
    if sector=='core':
        return 'inner_core'
    # An actually attained selected cell, not the intended target, supports a
    # claim about space outside the narrow TT256 nominal receiving box.
    verified=proof['exact_new_cell'] or proof['physical_new_cell']
    if verified is not None:
        lo,hi=np.asarray(design.inner.BOUNDS[:3]).T
        point=np.asarray(verified['state'][1:4])
        return 'outer_cell' if np.any((point<lo)|(point>hi)) else 'other_certified_cell'
    if proof['same_cell_touch'] and place['near_contact']:
        lo,hi=np.asarray(design.inner.BOUNDS[:3]).T
        point=np.asarray(place['near_contact']['ball'])
        return 'outer_cell_touch' if np.any((point<lo)|(point>hi)) else 'other_cell_touch'
    p=place['receive_line']
    if sector in ('left','right') and p is not None and abs(p['xyz'][0])>=.28:
        return 'outer_measured_wing'
    return 'other_or_censored'


def ordinary_requests(r,evidence):
    ledger={}; original=r['placements']['requested']
    for i,q in enumerate(original):
        right=original[i+1]['time_s'] if i+1<len(original) else float('inf')
        fed=any(e['kind']=='legal_return' and e['side']==1 and q['time_s']<=e['time']<right for e in r['events'])
        ledger[i]=dict(profile=design.WIDE,legal_feed=fed,actual=i in evidence)
    return ledger


def tally_requests(q,z):
    z['requested']+=1; z['legally_fed']+=q['legal_feed']; z['actual']+=q['actual']
    z['no_legal_feed']+=not q['legal_feed']; z['far_failure_after_legal_feed']+=q['legal_feed'] and not q['actual']


def doses(doc, own):
    by_phase=defaultdict(Counter); transitions=defaultdict(list)
    requests=defaultdict(Counter); paid_groups={}; arrivals=defaultdict(set); rows=[]
    for ordinal,(c,r) in enumerate(zip(doc['cards'],doc['rows']),1):
        t=r['tt290' if own else 'tt287']; phase=t['phase'] if own else 'all_wide'
        a=by_phase[phase]; a['starts']+=1; a['legal_offers']+=t['legal_offers'];a['resolved']+=t['resolved']
        a['paid']+=t['paid'];a['misses']+=t['misses'];a['unresolved']+=t['unresolved']
        a['credited_fragments']+=r['planner'].get('credited_fragments',0)
        a['cpu_s']+=r['runtime_cpu_s'];a['wall_s']+=t['wall_s'];a['game_s']+=r['tt243']['native_game_s']
        a['no_legal_opening']+=not bool(r['placements']['delivered'])
        evidence={o['leg']:o for o in r['tt278']}
        inner_proof={w['leg']:w for w in t.get('inner_actual_proof',[])}
        ledgers={w['leg']:w for w in t.get('requests',[])}
        if not own:
            ledgers=ordinary_requests(r,evidence)
        for q in ledgers.values():
            tally_requests(q,requests[q['profile']])
        paid_no=0; prev=None; selected=Counter(); exposure=[]
        for o in r['placements']['delivered']:
            i=o['leg']; proof=evidence[i]; policy=ledgers[i]['profile']
            cls=box_outer(o,proof); spatial_sector=(proof['selection'] or {}).get('sector')
            if policy==design.CORE:
                support=inner_proof.get(i,{})
                state='validated_inner' if support.get('proof') or support.get('early_blade_contact') else 'unresolved_inner'
            else:
                state='ordinary'
            selected[spatial_sector or 'unknown']+=1
            identity=arrival(r['events'],o)
            comp=dict(release=c['id'],leg=i,profile=policy,spatial=cls,sector=spatial_sector,paid=bool(o['near_landed']),
                      touched=bool(o['near_contact']),identity=identity,inner_evidence=state,
                      measured_receive_line=o['receive_line'],bounce=o['near_bounce']['location'])
            arrivals[policy].add(identity)
            a[f'actual_{cls}']+=1; a[f'paid_{cls}']+=comp['paid']
            if i==0:
                a[f'opening_actual_{cls}']+=1;a[f'opening_paid_{cls}']+=comp['paid']
            if comp['paid']:
                paid_no+=1; paid_groups[(ordinal,paid_no)] = (phase,comp)
            if prev is not None and i==prev['leg']+1 and prev['paid']:
                fields=dict(previous=prev,current=comp)
                transitions['all'].append(fields)
                if prev['profile']==design.CORE and policy==design.WIDE:
                    transitions['borrowed_inner_to_wide'].append(fields)
                    if cls.startswith('outer_') and prev['inner_evidence']=='validated_inner':
                        transitions['verified_borrowed_inner_to_outer'].append(fields)
                if prev['spatial']=='inner_core' and cls.startswith('outer_'):
                    transitions['actual_core_to_outer'].append(fields)
                if prev['spatial'].startswith('outer_') and cls.startswith('outer_'):
                    transitions['actual_outer_to_outer'].append(fields)
                if prev['spatial'].startswith('outer_'):
                    transitions['after_paid_outer'].append(fields)
            exposure.append(comp)
            prev=comp
        if paid_no!=t['paid']:
            raise ValueError('Credit chronology must account for exactly paid attempts')
        rows.append(dict(id=c['id'],phase=phase,ordinal=ordinal,inner_attempts=t.get('inner_requests',0),
                         own=t['paid'],offered=t['legal_offers'],resolved=t['resolved'],misses=t['misses'],
                         sectors=dict(selected),exposure=exposure,ending=r['events'][-1].get('reason'),
                         cpu_s=r['runtime_cpu_s'],wall_s=t['wall_s']))
    transition_specs=('all','borrowed_inner_to_wide','verified_borrowed_inner_to_outer','actual_core_to_outer',
                      'actual_outer_to_outer','after_paid_outer')
    return dict(by_phase=dict(by_phase),requested_and_delivered=dict(requests),per_start=rows,
                distinct_native_arrivals={k:len(v) for k,v in arrivals.items()},
                transitions={k:dict(offered=len(transitions[k]),paid=sum(r['current']['paid'] for r in transitions[k]),
                                    starts=sorted({r['current']['release'] for r in transitions[k]}),rows=transitions[k])
                             for k in transition_specs}),paid_groups


def retained(file, groups, start):
    original=load_rows(NORMAL.SOURCE); now=load_rows(file)
    remembered=defaultdict(Counter); unique=defaultdict(set); touched=defaultdict(set)
    new=len([r for r in now if r[2][0]=='live' and r[2][1]>start])
    older=now[:-new] if new else now
    if not all(identical(a,b) for a,b in zip(older,original[len(original)-len(older):],strict=True)):
        raise ValueError('Retained old FIFO rows no longer match the common original bank')
    for _,_,tag in (now[-new:] if new else []):
        _,serial,paid=tag; phase,e=groups[(serial-start,paid)]
        kind=(phase+'/'+e['profile'],phase+'/'+e['spatial'])
        for k in kind:
            remembered[k]['fragments']+=1;unique[k].add(tag);touched[k].add(e['release'])
    return dict(all=len(now),prior=len(older),inserted_and_still_retained=new,
                classes={k:dict(v,actual_legal_returns=len(unique[k]),distinct_starts=len(touched[k]))
                         for k,v in remembered.items()})


def held_stats(d):
    own=[r['score']['learner'] for r in d['rows']]; far=[r['score']['opponent'] for r in d['rows']]
    cls=defaultdict(Counter); requests=Counter()
    for r in d['rows']:
        for q in ordinary_requests(r,{o['leg'] for o in r['placements']['delivered']}).values():
            tally_requests(q,requests)
        for o,q in zip(r['placements']['delivered'],r['tt278'],strict=True):
            k=box_outer(o,q); cls[k]['actual']+=1;cls[k]['touched']+=q['touching'];cls[k]['paid']+=q['paid']
    return dict(scores=own,far=far,own_total=sum(own),far_total=sum(far),median=float(np.median(own)),
                zero=own.count(0),best=max(own),at_least={str(k):sum(n>=k for n in own) for k in (5,15,30,100)},
                no_delivery=sum(n==0 for n in far),physical_sectors=dict(cls),
                actual_delivery_accounting=dict(requests),
                cpu_s=sum(r['runtime_cpu_s'] for r in d['rows']),native_s=sum(r['tt243']['native_game_s'] for r in d['rows']))


def pair(a,b):
    out=[]; changes=Counter(); transitions=Counter(); after_outer=Counter(); outer_matches=Counter()
    for c,u,v in zip(a['cards'],a['rows'],b['rows'],strict=True):
        exact=NORMAL.same_offers(u,v)
        ua=u['placements']['delivered']; va=v['placements']['delivered']
        um={p['leg']:box_outer(p,q) for p,q in zip(ua,u['tt278'],strict=True)}
        vm={p['leg']:box_outer(p,q) for p,q in zip(va,v['tt278'],strict=True)}
        for e in exact:
            tag=f'{int(e["near_paid"][0])}_to_{int(e["near_paid"][1])}'
            changes[tag]+=1
            i,j=e['before_leg'],e['after_leg']
            e['spatial']=[um[i],vm[j]]
            if all(s.startswith('outer_') for s in e['spatial']):
                outer_matches[tag]+=1
            if i and j:
                # Require that both previous actual arrivals were also the
                # same and paid before identifying a matched recovery transition.
                started=next((q for q in exact if q['before_leg']==i-1 and q['after_leg']==j-1),None)
                if started and started['near_paid']==[True,True]:
                    e['previous_common_paid']=True
                    transitions[tag]+=1
                    e['previous_spatial']=[um[i-1],vm[j-1]]
                    if all(s.startswith('outer_') for s in e['previous_spatial']):
                        after_outer[tag]+=1
        out.append(dict(id=c['id'],own=[r['score']['learner'] for r in (u,v)],far=[r['score']['opponent'] for r in (u,v)],
                        exact=exact,blank=[not ua,not va]))
    d=[v['own'][1]-v['own'][0] for v in out]
    large=max(range(len(d)),key=lambda i:abs(d[i])); pos=max(range(len(d)),key=lambda i:d[i])
    return dict(rows=out,matched_actual_pay=dict(changes),matched_actual_outer_pay=dict(outer_matches),
                matched_after_previous_common_paid=dict(transitions),matched_after_previous_common_outer_paid=dict(after_outer),
                delta=paired_delta(d),
                without_largest_abs=dict(id=out[large]['id'],delta=paired_delta(d[:large]+d[large+1:])),
                without_largest_gain=dict(id=out[pos]['id'],delta=paired_delta(d[:pos]+d[pos+1:])) if d[pos]>0 else None)


def practice_overlap(ordinary,mixed):
    records=[]
    for c,a,b in zip(ordinary['cards'],ordinary['rows'],mixed['rows']):
        if a['shot']['id']!=b['shot']['id'] or c['id']!=a['shot']['id']:
            raise ValueError('Not the same assigned practice prefix')
        vals=NORMAL.same_offers(a,b)
        records.append(dict(release=c['id'],phase=b['tt290']['phase'],own_ordinary_mixed=[r['score']['learner'] for r in (a,b)],
                            legal_offered=[r['score']['opponent'] for r in (a,b)],same_arrivals=vals,
                            same_memory_at_entrance=a['memory']['before']==b['memory']['before']))
    return records


def assess():
    p=checked(); b=_read(design.BOUNDARY); w=NORMAL.complete_boundary()
    d,u=(_read(f) for f in (design.LIVE,NORMAL.LIVE))
    histories={}
    for k,x,own,file in (('mixed',d,True,design.LIVE),('ordinary',u,False,NORMAL.LIVE)):
        q,s=doses(x,own);q['retention']=retained(file,s,p['start_serial']);histories[k]=q
    a={k:_read(v) for k,v in PANELS.items()}
    targets=(p['source_digest'],w['final'],b['memory'])
    for (kind,h),memory in zip(a.items(),targets,strict=True):
        if (h['cards']!=p['assessment'] or len(h['rows'])!=len(p['assessment']) or any(
                x['memory']['before']!=memory or x['memory']['after']!=memory for x in h['rows'])):
            raise ValueError(f'Incomplete or changed held ledger for {kind}')
    results=dict(protocol=_hash(design.PLAN),analysis_sha256=_hash(Path(__file__)),compile=dict(mixed=b,ordinary=w),
                 training=histories,held={k:held_stats(d) for k,d in a.items()},
                 common_practice_start_prefix=practice_overlap(u,d),
                 mixed_vs_ordinary=pair(a['ordinary_exit'],a['mixed_exit']),
                 mixed_vs_entrance=pair(a['entrance'],a['mixed_exit']),
                 ordinary_vs_entrance=pair(a['entrance'],a['ordinary_exit']),
                 panel_sha256={k:_hash(v) for k,v in PANELS.items()})
    _write(OUT,results)
    print('TT290 held', {k:(v['scores'],v['median'],v['own_total']) for k,v in results['held'].items()},flush=True)


def verify():
    result=_read(OUT)
    if result['protocol']!=_hash(design.PLAN):
        raise ValueError('Verify only the completed frozen course')
    item=next((dict(id=r['id'],**q) for r in result['mixed_vs_ordinary']['rows'] for q in r['exact']
               if q['near_paid']==[False,True]),None)
    proof={}
    if item:
        for role in ('ordinary_exit','mixed_exit'):
            d=_read(PANELS[role]);r=next(r for r in d['rows'] if r['shot']['id']==item['id'])
            q=NORMAL.fresh.replay_record(role,d,r)
            if q['clearance']['penetration_samples'] or q['clearance']['samples']<=0:
                raise ValueError('New identical arrival differed in independent replay')
            proof[role]=q
    aliased=None
    oldproof=NORMAL.ROOT/'native-witness.json'
    if oldproof.exists():
        archive=_read(oldproof); match=archive.get('match') or {}
        ident=match.get('id')
        lost=next((dict(id=r['id'],**q) for r in result['mixed_vs_ordinary']['rows'] for q in r['exact']
                   if r['id']==ident and q['incoming_sha256']==match.get('incoming_sha256') and q['near_paid']==[True,False]),None)
        if lost and archive.get('replays'):
            verified={k:next(r for r in _read(path)['rows'] if r['shot']['id']==ident) for k,path in PANELS.items()}
            entrance,mixed=(verified[k] for k in ('entrance','mixed_exit'))
            if entrance['actions']==mixed['actions'] and all(digest_json(entrance[k])==digest_json(mixed[k])
                                                       for k in ('events','placements','score')):
                for role,name in (('before','entrance'),('after','ordinary_exit')):
                    v=archive['replays'][role]
                    if v['native_sha256']!=digest_json(verified[name]['events']) or v['clearance']['penetration_samples']:
                        raise ValueError('Reused native replay does not match both archived physical outcomes')
                aliased=dict(against_ordinary=lost,original_witness=str(oldproof),original_witness_sha256=_hash(oldproof),
                             exact_mixed_equals_entrance_actions_events_placements_scores=True,
                             common_action_sha256=digest_json(mixed['actions']),
                             native_sha256=digest_json(mixed['events']),mode='Existing replay reused, no new held rollout')
    _write(VERIFY,dict(result_sha256=_hash(OUT),first_exact_new_paid_match=item,proof=proof,same_miss_as_verified_entrance=aliased))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('assess','verify'))
    {'assess':assess,'verify':verify}[p.parse_args().stage]()
