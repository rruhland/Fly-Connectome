"""Actual ordinary FIFO practice and matched frozen controls on TT311 low feeds."""
from argparse import ArgumentParser
from ast import literal_eval
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt311_low_practice_opponent as commission, tt287_ordinary_cell_learning as game
from . import tt307_carried_transfer as ordinary, tt296_online_retention as entrance
from .tt258_matched_receives import arrival
from .tt286_expanded_flight_audit import timed_path
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt314_low_course')
PLAN=ROOT/'protocol.json'
FROZEN_PLAN=ROOT/'frozen-plan.json'
ORDINARY_PLAN=ROOT/'ordinary-plan.json'
HELD_PLAN=ROOT/'held-plan.json'
SOURCE=entrance.FIFO
COMMISSION=commission.ROOT/'practice.json.gz'
TT311_RESULTS=commission.ROOT/'results.json'
N=12
BASE_TRACE=game.active.Trace
TT315=Path('artifacts/tt315_new_low_holdout')


def tape(role):
    return ROOT/(role+'.json.gz')


def qualified(tape_file,gate,qualification=None):
    """Retain all and only immutable physically verified commissioning lows, in file order."""
    doc=_read(tape_file)
    gate_cards=gate['cards']; rows=doc['rows']
    if len(gate_cards)!=len(rows):
        raise ValueError('Incomplete stationary commissioning')
    chosen=[]; omitted=[]
    for j,(c,r) in enumerate(zip(gate_cards,rows,strict=True)):
        if r['card']!=c or r['shot']!=gate['shots'][str(c['id'])]:
            raise ValueError('Commissioning changed an assigned launch')
        q=r['observations'][0] if r['observations'] else {}
        off=r['placements']['delivered'][0] if r['placements']['delivered'] else None
        cert=commission.through(q['path'],gate) if off and q.get('path') else None
        good=bool(cert and cert['low'] and cert['right'])
        if qualification is not None:
            expected=qualification[j]['deep_interval']
            if cert!=expected:
                raise ValueError('Rebuilt flight proof and stationary ledger disagree')
        if good:
            chosen.append(dict(card=c,shot=r['shot'],source_ordinal_zero_based=j,
                               incoming_sha256=arrival(r['events'],off),native_low_path=cert,
                               commissioned_first_far_contact=off['far_contact'],
                               commissioned_first_near_bounce=off['near_bounce'],events_sha256=digest_json(r['events'])))
        else:
            omitted.append(dict(id=c['id'],ordinal=j,legal_delivery=bool(off),interval=cert))
    return chosen,omitted


def seal():
    if PLAN.exists():
        return checked(PLAN)
    gate=commission.seal(); docs=_read(COMMISSION)
    if docs['plan_sha256']!=_hash(commission.PLAN) or docs['role']!='practice':
        raise ValueError('Need actual TT311 practice-law commissioning')
    chosen,omitted=qualified(COMMISSION,gate,_read(TT311_RESULTS)['practice']['rows'])
    if len(chosen)!=N:
        raise ValueError('The full independent qualifying subset must contain twelve starts')
    start=_read(SOURCE); box=ordinary.seal(); original=ordinary.verify('before',box)
    if start['rows'][-1]['memory']['after']!=original['rows'][0]['memory']['before']:
        raise ValueError('TT307 ordinary reproducibility control must use the same entering FIFO')
    with np.load(game.weights(SOURCE)) as k:
        serial=int(k['serial'])
    cards=[x['card'] for x in chosen]
    picked=dict(practice=cards,assessment=cards,shots={str(x['card']['id']):x['shot'] for x in chosen},
               min_practice_starts=N,dose=10**8,ready=gate['ready'],cap=game.CAP,
               envelope={k:gate[k] for k in ('depth','x','z_max_exclusive')},first=chosen,qualified_no_outcomes=True,
               non_qualifying_stationary_starts=omitted,start_signature=start['rows'][-1]['memory']['after'],
               start_serial=serial,
               inputs={str(f):_hash(f) for f in (commission.PLAN,COMMISSION,TT311_RESULTS,SOURCE,game.weights(SOURCE),
                    ordinary.PLAN,ordinary.tape('before'),game.weights(ordinary.tape('before')),Path(commission.__file__),
                    Path(game.opponent.__file__),game.opponent.ATLAS,game.opponent.ROUTES,*game.opponent.OFFER_SOURCES)},
               question='All twelve geometry-only qualifying TT311 starts, original order, same independently commissioned first far inputs, '
                    'original random TT273 later streams. Ordinary frozen from the TT296 FIFO entrance versus unchanged live ordinary reward '
                    'writes within and between games. No replacement for a different actual first ball, no-feed, score or missing path. '
                    'Assess the reached FIFO without writes both on independent separately commissioned low openings and the exact TT307 ordinary holdout. '
                    'Reuse the already completed same-source TT307 ordinary assessment before control.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,picked)
    _write(FROZEN_PLAN,picked)
    _write(ORDINARY_PLAN,dict(picked,assessment=box['assessment'],
           shots={str(c['id']):box['shots'][str(c['id'])] for c in box['assessment']},first=[],
           original_ordinary_control=str(ordinary.tape('before'))))
    print('TT314 sealed',[(c['id'],c['index']) for c in cards],flush=True)
    return picked


def checked(plan):
    p=_read(plan)
    if any(_hash(Path(f))!=h for f,h in p['inputs'].items()):
        raise ValueError('Role source or exact original plant inputs changed')
    return p


def seal_held(folder=TT315):
    ini=seal()
    if HELD_PLAN.exists():
        return checked(HELD_PLAN)
    p,rec,physical=[folder/k for k in ('protocol.json','held.json','practice.json.gz')]
    gate=_read(p); frozen=_read(rec); native=_read(physical)
    if frozen['plan_sha256']!=_hash(p) or frozen['native_tape_sha256']!=_hash(physical) or native['plan_sha256']!=_hash(p):
        raise ValueError('Independent held source changed')
    people,skipped=qualified(physical,gate)
    if len(people)!=16 or [k['card'] for k in people]!=frozen['cards'] or [c['id'] for c in frozen['cards']]!=frozen['ids']:
        raise ValueError('Must use all sixteen independently commissioned original holdout cards')
    if {k['card']['id'] for k in people}&{k['id'] for k in ini['practice']}:
        raise ValueError('Independent held low roster overlaps practice')
    if gate['ready']!=ini['ready'] or {k:gate[k] for k in ini['envelope']}!=ini['envelope']:
        raise ValueError('Independent held geometry, certification or stock posture differs')
    out=dict(ini,assessment=frozen['cards'],practice=[],first=people,
             non_qualifying_stationary_starts=skipped,commissioned_held_invitation_bookkeeping=frozen['counts'],
             shots={str(c['id']):gate['shots'][str(c['id'])] for c in frozen['cards']},
             inputs=ini['inputs']|{str(f):_hash(f) for f in (p,rec,physical)})
    _write(HELD_PLAN,out)
    print('TT314 sealed held',frozen['ids'],flush=True)
    return out


class DetailedTrace(BASE_TRACE):
    """Record actual depth envelope before a touch can invalidate the future flight."""
    envelope=None
    def result(self, placements, events):
        r=super().result(placements,events)
        for q,o in zip(r,placements['delivered'],strict=True):
            path=timed_path(self,o,events)
            cert=commission.through(path,self.envelope)
            q['tt314_observed_full_depth']=cert
            q['tt314_contact_center_xyz']=o['near_contact']['ball'] if o['near_contact'] else None
            q['tt314_last_inbound_sample']=path[-1,:7].tolist() if len(path) else None
        return r


def completed(role, plan, source=SOURCE):
    p=checked(plan); d=_read(tape(role)); live=role=='live'
    cards=p['practice' if live else 'assessment']; earliest=_read(source)['rows'][-1]['memory']['after']
    if (d['cards']!=cards or d['plan_sha256']!=_hash(plan) or d['carry_sha256']!=_hash(source)
         or _hash(game.weights(tape(role)))!=d['checkpoint_sha256'] or d['cap']!=game.CAP):
        raise ValueError('Wrong fixed tape or delivered checkpoint')
    now=earliest
    for c,r in zip(cards,d['rows'],strict=True):
        if (r['shot']!=p['shots'][str(c['id'])] or r['memory']['before']!=now or
                not live and r['memory']['after']!=earliest):
            raise ValueError('Lapsed continuous online state or wrong frozen release/initialization')
        now=r['memory']['after']
    if not live:
        with np.load(game.weights(source)) as a,np.load(game.weights(tape(role))) as b:
            if not all(np.array_equal(a[k],b[k]) for k in ('states','goals','tags')):
                raise ValueError('A frozen assessment changed the measured contents of the FIFO')
    return d


def play(role):
    seal(); low_condition=role!='ordinary-after'; live=role=='live'
    plan=PLAN if live else FROZEN_PLAN if role=='frozen' else ORDINARY_PLAN if role=='ordinary-after' else HELD_PLAN
    p=checked(plan); side=SOURCE
    if role in ('ordinary-after','held-after'):
        completed('live',PLAN)
        side=tape('live')
    cards=p['practice' if live else 'assessment']
    def measurements(path):
        if Path(path)!=game.FEEDS:
            raise ValueError('Unexpected measured route')
        return {int(k):v for k,v in p['shots'].items()}
    class ScopeTrace(DetailedTrace):
        envelope=p['envelope']
    with (patch.object(game.MP,'measured_launches',measurements),patch.object(game,'FORKS',()),
          patch.object(game,'checked',lambda:p),patch.object(game.active,'Trace',ScopeTrace),
          patch.object(game.opponent,'portfolio',commission.menu) if low_condition else nullcontext()):
        game.evaluate(role=role,plan=plan,path=tape(role),source=side,draw_count=len(cards),live=live)
    return completed(role,plan,side)


def first_far_separation(events,o):
    a,b=o['far_contact']['time'],o['near_bounce']['time']
    return next(e for e in events if e['kind']=='separation' and e.get('collider')=='rival_racket' and a<=e['time']<=b)


def exact_first(row, source_row):
    """Watch physical equality before any possible censor at the moving near hand."""
    source_offer=source_row['placements']['delivered'][0]
    actual=next((q for q in row['placements']['delivered'] if q['leg']==0),None)
    if not actual:
        return dict(same=False,reason='first_legal_arrival_absent',actual=None,
                    commissioned_incoming_sha256=arrival(source_row['events'],source_offer))
    a=actual;k=source_offer
    left=first_far_separation(row['events'],a);right=first_far_separation(source_row['events'],k)
    cmp={'far_contact':digest_json(a['far_contact'])==digest_json(k['far_contact']),
         'powered_far_separation':digest_json(left)==digest_json(right),
         'first_legal_near_bounce':digest_json(a['near_bounce'])==digest_json(k['near_bounce'])}
    ky=arrival(row['events'],a);expect=arrival(source_row['events'],k)
    if (ky==expect)!=all(cmp.values()):
        raise ValueError('Exact physical identity and individual receipt flags disagree')
    return dict(same=ky==expect,components=cmp,actual_incoming_sha256=ky,commissioned_incoming_sha256=expect,
                actual=dict(far_contact=a['far_contact'],far_separation=left,near_bounce=a['near_bounce']),
                commissioned=dict(far_contact=k['far_contact'],far_separation=right,near_bounce=k['near_bounce']))


def summarize_point(row,card,p,stationary=None,*,practice_law):
    all_offers=row['placements']['delivered']; req=row['placements']['requested'];o={v['leg']:v for v in all_offers}
    events=row['events']; terminal=next((e for e in reversed(events) if e['kind'] in ('point','timeout','let')),None)
    for q in req:
        fn=commission.menu if practice_law else commission.ORDINARY
        if q['portfolio']!=fn(card,q['leg']):
            raise ValueError('Recorded TT273 random plan changed, including later random replies')
    qual=exact_first(row,stationary) if stationary else None
    traces={w['leg']:w for w in row['tt278']}; summary=[]; faults=[]
    for j,q in enumerate(req):
        stop=req[j+1]['time_s'] if j+1<len(req) else float('inf')
        feed=any(e['kind']=='legal_return' and e['side']==1 and q['time_s']<=e['time']<stop for e in events)
        if q['leg'] not in o:
            faults.append(dict(leg=q['leg'],legal_far_feed=feed,terminal=(terminal or {}).get('reason')))
    for q in all_offers:
        leg=q['leg']; tr=traces[leg]; hit=q['near_contact']; pay=bool(q['near_landed']); xyz=hit['ball'] if hit else None
        cert=tr.get('tt314_observed_full_depth'); in_slab=bool(cert and cert['low'] and cert['right'])
        clock=q['far_contact']['time']; closing=hit['time'] if hit else (
            o[leg+1]['far_contact']['time'] if leg+1 in o else (terminal or events[-1])['time'])
        searches=[s for s in row['searches'] if clock<=s['tick']/60<=closing]
        chosen=[s for s in searches if s.get('chosen')]
        robust=bool(chosen and chosen[-1].get('robust',0)==2)
        genuinely_low=xyz is not None and xyz[2]<p['envelope']['z_max_exclusive']
        strictly_in_gate=(genuinely_low and p['envelope']['x'][0]<=xyz[0]<=p['envelope']['x'][1]
                    and p['envelope']['depth'][1]<=xyz[1]<=p['envelope']['depth'][0])
        powered=pay and leg+1 in o
        winner=pay and not powered and (terminal or {}).get('kind')=='point' and terminal['winner']==1
        summary.append(dict(leg=leg,opening=leg==0,paid=pay,paid_then_powered_legal_reply=powered,paid_point_winner=winner,
                          touch=hit is not None,contact_ball_center=xyz,
                          truly_low_contact=genuinely_low,truly_low_right_deep_contact=bool(strictly_in_gate),
                          available_active_depth_witness=cert,active_observed_full_low_right=in_slab,
                          active_contact_censors_full_depth=bool(hit and cert is None and xyz[1]>p['envelope']['depth'][1]),
                          observed_longitudinal_finite=tr.get('tt314_last_inbound_sample'),
                          last_chosen_model_robust_two=robust,last_chosen_tip=chosen[-1] if chosen else None,
                          actual_selection=q['selected_sector'],
                          actual_high_travel_proof=tr['proof_kind'],
                          actual_incoming_sha256=arrival(events,q)))
    if len(o)!=row['score']['opponent'] or sum(q['paid'] for q in summary)!=row['score']['learner']:
        raise ValueError('Scored ball changed while reporting')
    return dict(id=card['id'],score=[row['score']['learner'],row['score']['opponent']],
          first_opening_qualification=qual,offers=summary,far_requests_without_a_legal_delivery=faults,
          original_ordinary_later_request_draws=sum(q['leg']>0 for q in req),terminal=terminal,
          fragments=row['planner'].get('credited_fragments',0),memory=row['memory'])


def aggregate(doc,p,*,stationary=None,practice_law):
    ref={q['card']['id']:q for q in _read(stationary)['rows']} if stationary else {}
    a=[summarize_point(r,c,p,ref.get(c['id']),practice_law=practice_law) for r,c in zip(doc['rows'],doc['cards'],strict=True)]
    for q in a:
        first=q['first_opening_qualification']
        if first and first['commissioned_incoming_sha256']!=next(x['incoming_sha256'] for x in p['first'] if x['card']['id']==q['id']):
            raise ValueError('Active qualifier used a different stationary trajectory than the sealed mandate')
    c=Counter();b=Counter(); d=Counter(); terminals=Counter()
    for g in a:
        c['assigned']+=1;c['own']+=g['score'][0];c['far']+=g['score'][1];c['new_earned_fragments']+=g['fragments']
        hit=g['first_opening_qualification']; matched=bool(hit and hit['same'])
        c['commissioned_opening_exact']+=matched
        c['commissioned_opening_missing_or_mismatch']+=bool(hit and not matched)
        terminal=g['terminal'] or {}
        terminals[(terminal.get('kind'),terminal.get('reason'),terminal.get('winner'))]+=1
        for q in g['far_requests_without_a_legal_delivery']:
            c['far_error_legal_feed' if q['legal_far_feed'] else 'far_never_received_legal_feed']+=1
        for q in g['offers']:
            kind='paid' if q['paid'] else 'touch_unpaid' if q['touch'] else 'no_touch'
            if q['opening']:
                c['opening_actual_legal_offer']+=1
                c['opening_own_return']+=q['paid']
                c['opening_true_low_contact']+=q['truly_low_contact']
                c['opening_true_low_right_deep_paid']+=q['truly_low_right_deep_contact'] and q['paid']
                c['opening_paid_then_powered_legal_reply']+=q['paid_then_powered_legal_reply']
                c['opening_paid_point_winner']+=q['paid_point_winner']
                c['opening_actual_depth_proof']+=q['active_observed_full_low_right']
                if matched:
                    c[f'qualified_opening_{kind}']+=1
                    c['qualified_opening_true_low_contact']+=q['truly_low_contact']
                    c['qualified_opening_true_low_paid']+=q['truly_low_contact'] and q['paid']
                    c['qualified_opening_true_low_right_deep_paid']+=q['truly_low_right_deep_contact'] and q['paid']
                    c['qualified_opening_contact_censors_deep_path']+=q['active_contact_censors_full_depth']
                    c['qualified_opening_paid_and_answered']+=q['paid_then_powered_legal_reply']
                    c['qualified_opening_true_low_paid_and_answered']+=q['truly_low_contact'] and q['paid_then_powered_legal_reply']
                    c['qualified_opening_paid_and_won']+=q['paid_point_winner']
                    c['qualified_opening_true_low_paid_and_won']+=q['truly_low_contact'] and q['paid_point_winner']
            else:
                c[f'later_{kind}']+=1
                c['later_true_low_right_deep_paid']+=q['truly_low_right_deep_contact'] and q['paid']
                c['later_paid_then_powered_legal_reply']+=q['paid_then_powered_legal_reply']
                c['later_paid_point_winner']+=q['paid_point_winner']
                b[(kind,'strict_low_depth_or_contact' if q['active_observed_full_low_right'] or q['truly_low_right_deep_contact']
                    else 'other_or_depth_unobserved')]+=1
            d[('opening' if q['opening'] else 'later','strong_2' if q['last_chosen_model_robust_two'] else 'weak_or_none',kind)]+=1
    own=[q['score'][0] for q in a]
    return dict(counts=dict(c),median_own=float(np.median(own)),max_own=max(own),
                terminals=[[*k,v] for k,v in sorted(terminals.items(),key=repr)],
                raw_full_depth_probe_in_archive=all('tt314_observed_full_depth' in w for r in doc['rows'] for w in r['tt278']),
                later_receipt_matrix=[[*k,v] for k,v in sorted(b.items())],
                last_chosen_nominal_robustness_diagnostic=[[*k,v] for k,v in sorted(d.items())],rows=a)


def pair(a,b):
    if a['cards']!=b['cards']:
        raise ValueError('Cannot compare different assigned draws')
    rows=[]; counters=Counter()
    for c,x,y in zip(a['cards'],a['rows'],b['rows'],strict=True):
        matches=game.same_offers(x,y)
        for o in matches:
            counters[tuple(o['near_paid'])]+=1
        rows.append(dict(id=c['id'],own=[r['score']['learner'] for r in (x,y)],far=[r['score']['opponent'] for r in (x,y)],
                         changed_commands=x['actions']!=y['actions'],exact_arrivals=matches))
    return dict(rows=rows,exact_arrival_payment_transitions=[[*k,v] for k,v in sorted(counters.items())],
                delta=game.paired_delta([r['own'][1]-r['own'][0] for r in rows]))


def turnover():
    p=checked(PLAN);d=completed('live',PLAN); baseline=completed('frozen',FROZEN_PLAN)
    a,b,f=(game.weights(k) for k in (SOURCE,tape('live'),tape('frozen')))
    with np.load(a) as old,np.load(b) as new,np.load(f) as rf:
        if not all(np.array_equal(old[k],rf[k]) for k in ('states','goals','tags')):
            raise ValueError('Frozen practice wrote to the bank')
        credited=[r['planner'].get('credited_fragments',0) for r in d['rows']];insertions=sum(credited)
        kept=len(old['tags'])-min(insertions,len(old['tags']))
        if kept and not all(np.array_equal(old[k][-kept:],new[k][:kept]) for k in ('states','goals','tags')):
            raise ValueError('Real online retained suffix differs from FIFO')
        if int(new['serial'])!=p['start_serial']+N or int(rf['serial'])!=p['start_serial']+N:
            raise ValueError('Exactly twelve full original controls must advance the same clock')
        earned=[t for t in map(literal_eval,new['tags']) if t[0]=='live' and t[1]>p['start_serial']]
        if len(earned)!=min(insertions,len(old['tags'])):
            raise ValueError('Actual updates and FIFO rows disagree')
        by_point=Counter(t[1] for t in earned)
        if kept and [by_point[p['start_serial']+i+1] for i in range(N)]!=credited:
            raise ValueError('Live per-point reward receipts and FIFO tags disagree')
        by_reward=Counter((t[1],t[2]) for t in earned)
        opening_writes=[]
        for i,r in enumerate(d['rows']):
            e=by_reward[(p['start_serial']+i+1,1)]
            first=next((x for x in r['placements']['delivered'] if x['leg']==0),None)
            if e and not (first and first['near_landed']):
                raise ValueError('First stored reward is not matched to a native opening landing')
            opening_writes.append(e)
    return dict(credited=credited,insertions=insertions,still_present_entrance_rows=kept,
                retained_opening_reward_fragments_by_point=opening_writes,
                retained_opening_reward_fragments=sum(opening_writes),
                retained_later_reward_fragments=len(earned)-sum(opening_writes),
                live_final=d['rows'][-1]['memory']['after'],frozen_final=baseline['rows'][-1]['memory']['after'],
                output_bank_sha256=_hash(b))


def report(*,practice_only=False):
    low=checked(PLAN);live=tape('live')
    groups={'frozen':(completed('frozen',FROZEN_PLAN),low,COMMISSION,True),
            'live':(completed('live',PLAN),low,COMMISSION,True)}
    pairs=[('frozen','live')]
    if not practice_only:
        h=checked(HELD_PLAN); p=checked(ORDINARY_PLAN)
        groups['held-before']=(completed('held-before',HELD_PLAN),h,TT315/'practice.json.gz',True)
        groups['held-after']=(completed('held-after',HELD_PLAN,live),h,TT315/'practice.json.gz',True)
        groups['ordinary-before']=(ordinary.verify('before',ordinary.seal()),p,None,False)
        groups['ordinary-after']=(completed('ordinary-after',ORDINARY_PLAN,live),p,None,False)
        pairs.extend([('held-before','held-after'),('ordinary-before','ordinary-after')])
    panel={k:aggregate(a,p,stationary=s,practice_law=l) for k,(a,p,s,l) in groups.items()}
    comparisons={a+'__'+b:pair(groups[a][0],groups[b][0]) for a,b in pairs}
    same_start=game.matched_fork(0,groups['frozen'][0]['rows'][0],groups['live'][0]['rows'][0])
    result=dict(roles=panel,pairs=comparisons,actual_fifo=turnover(),first_shared_bank_causality_check=same_start)
    file=ROOT/('practice-results.json' if practice_only else 'results.json')
    _write(file,result)
    for name,q in panel.items(): print(name,q['counts'],flush=True)
    print(result['actual_fifo'],flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__); a.add_argument('stage',choices=('seal','held-seal','live','frozen','ordinary-after','held-before','held-after','practice-report','report'))
    opts=a.parse_args()
    if opts.stage=='seal':seal()
    elif opts.stage=='held-seal':seal_held()
    elif opts.stage in ('practice-report','report'):report(practice_only=opts.stage=='practice-report')
    else: play(opts.stage)
