"""Summarize a single guarded bank against the exactly matched ordinary FIFO course."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

from . import tt371_long_report as fair, tt374_functional_online as t
from .tt370_functional_guard import row_id
from .tt19_view_full_game import digest_json
from .tt49_cumulative_memory import load_rows
from .tt4_transfer_trial import _hash,_read,_write

h=t.h


def practice_summary():
    d=t.file('practice'); n=len(_read(d)['rows']); seq=t.valid(d,n)
    walks=[]; counters=Counter(); total=Counter(); old=set(map(row_id,load_rows(t.SOURCE))); end={row_id(q):q[-1] for q in load_rows(d)}
    for i,r in enumerate(seq['rows'],1):
        a=r['tt374']; sc=r['score']; v=Counter()
        payments=[v for v in sc['shots'] if v['side']==1]; searches={v['tick']:v for v in r['searches']}
        for q,pay in zip(a['receipts'],payments,strict=True):
            v[q['status']]+=1; v['guards/'+q['guard']]+=1; v['verify/'+q['verify_status']]+=1
            if q['guard']=='new_actual_paid_anchor':
                g=q['new_guard']; tick=g['tick']; use=searches.get(tick,{}).get('chosen')
                if (not use or not use.startswith('credited') or use!=g['used_source'] or not any(r['actions'][tick]) or
                    tick*h.DT>=pay['landing'] or not 0<q['optical_turn_tick']-tick<=t.CREDIT_WINDOW or
                    len(g['ordered_goal_fingerprints'])!=7 or not g['locked_rows']):
                    raise ValueError('The saved guard does not belong to a real issued paid-lease observation')
                v['actually_guarded_leases']+=1
            v['would_offer_rows']+=q['ordinary_would_write'];v['admitted_rows']+=q['written'];
            v['all_unadmitted_rows']+=q['ordinary_would_write']-q['written']
            v['crowding_blocked_rows']+=q['ordinary_would_write'] if q['status']=='protected_slate_crowding' else 0
            v['noncrowding_blocked_rows']+=q['ordinary_would_write'] if q['status']=='no_equal_unprotected_groups' else 0
        counters.update(v);total.update(a['metered_cpu_s'])
        walks.append(dict(index=i,id=r['shot']['id'],scores=[sc[k] for k in ('learner','opponent')],rows=dict(v),
                          guards_out=len(a['guards_after']['anchors']),motor_same=r['memory']['before']==r['memory']['after'],
                          metered_cpu_s=a['metered_cpu_s']))
    wanted=seq['rows'][-1]['tt374']['guards_after']['anchors']; protected={v for p in wanted for v in p['locked_rows']}
    if not protected<=end.keys():raise ValueError('Guard lost protected paired row')
    groups=dict(original_rows_remaining=len(old&end.keys()),new_rows_remaining=len(end.keys()-old),
                actual_final_guards=len(wanted),final_guarded_distinct_rows=len(protected),
                previously_earned_guarded_rows_at_common_entrance=len(protected&old),
                new_this_course_guarded_rows=len(protected-old))
    exact=sum(sum(p['rows'].get(k,0) for p in walks) for k in ['all_unadmitted_rows','admitted_rows'])
    if exact!=counters['would_offer_rows']:raise ValueError('Extra or missing paid candidate packet')
    if n>=12:
        mid=t.valid(t.ROOT/'practice-12.json.gz',12)
        if mid['rows']!=seq['rows'][:12]:raise ValueError('Humans could not restore same midpoint')
    out=dict(n=n,scored_tape=str(d),scored_tape_sha256=_hash(d),rows=walks,
              timing=dict(total=dict(total),sum_ordinary_actor_reported_cpu_s=sum(r['runtime_cpu_s'] for r in seq['rows'])),
              paid_ledger=dict(counters),retention=groups,physical=fair.physical_summary(seq),
              actively_guarded=True,
              scope='Genuine same-actor achieved query side, with no TT320 or preset task anchors and no new command-side proposal.')
    f=t.ROOT/('practice-results.json' if n==t.shared.DOSE else 'practice-progress.json');_write(f,out)
    print('TT374',n,out['physical']['own'],out['physical']['far'],out['paid_ledger'],out['retention'],flush=True)
    return out,seq


def full():
    p,baseline=t.seal();guard,doc=practice_summary();
    if guard['n']!=t.shared.DOSE:raise ValueError('All practice points not yet saved')
    fifo=t.shared.validate_training(t.shared.LIVE,t.shared.DOSE); f=dict(total=fair.physical_summary(fifo),
        memory=fair.retention(t.SOURCE,t.shared.LIVE,sum(r['planner'].get('credited_fragments',0) for r in fifo['rows'])))
    detail={};norm=[]
    for u,v in zip(fifo['rows'],doc['rows'],strict=True):
        if u['shot']!=v['shot']:raise ValueError('Real parallel practice release mismatch')
        k=next((i for i,(q,r) in enumerate(zip(u['actions'],v['actions'])) if q!=r),None)
        shared_enter=u['memory']['before']==v['memory']['before']
        if shared_enter:
            win=next((a['landing'] for a in u['score']['shots'] if a['side']==1),None)
            protected_prefix=int(np.ceil(win/h.DT-1e-8)) if win is not None else len(u['actions'])
            if u['actions'][:protected_prefix]!=v['actions'][:protected_prefix] or (k is not None and k<protected_prefix):
                raise ValueError('Treatment changed a true common entrance before any genuine write')
        norm.append(dict(id=u['shot']['id'],first_different_control=k,complete_native_tape_equal_when_controls_equal=bool(k is None and u['events']==v['events']),
                         entering_bank_exact=shared_enter,
                         learner=[u['score']['learner'],v['score']['learner']],far=[u['score']['opponent'],v['score']['opponent']]))
    for scope in ('fresh','reuse'):
        G=t.G; pool=t.shared.ROOT;want=baseline['decks'][scope]; w=t.scope_plan(scope);
        before=pool/'fresh-six.json.gz' if scope=='fresh' else Path(baseline['base']['reuse']['fresh-ordinary-trained'])
        earlier=t.shared.t.deck('fresh-ordinary') if scope=='reuse' else w
        docs={'after-six':fair.frozen(before,t.SOURCE,want,earlier),
              'fifo':fair.frozen(pool/(scope+'-final.json.gz'),t.shared.LIVE,want,w),
              'guard':fair.frozen(t.file(scope),t.file('practice'),want,w)}
        if t.verify_frozen(scope)!=docs['guard']:raise ValueError('Treatment observer and common frozen verifier disagree')
        srcs={'after-six':before,'fifo':pool/(scope+'-final.json.gz'),'guard':t.file(scope)}
        if scope=='reuse':
            srcs['entrance']=Path(baseline['base']['reuse']['fresh-entry']);
            docs['entrance']=fair.frozen(srcs['entrance'],t.shared.ENTRANCE,want,earlier)
        summaries={i:fair.physical_summary(q) for i,q in docs.items()}; keys=['after-six','fifo']
        pairs={k:fair.physical.pair(docs[k],docs['guard'],summaries[k],summaries['guard']) for k in keys}
        detail[scope]=dict(roles=summaries,paired_vs_guard=pairs,
              source_hashes={k:dict(tape_sha256=_hash(q),weight_sha256=_hash(G.weights(q))) for k,q in srcs.items()},
              promotion={k:fair.promotion(summaries[k],summaries['guard'],pairs[k]) for k in keys},
              reused_scope=scope=='reuse')
    out=dict(protocol_sha256=_hash(t.PLAN),frozen=detail,practice_guard=guard,practice_fifo=f,practice_actual_branches=norm)
    _write(t.ROOT/'results.json',out)
    for k,q in detail.items():
        print(k,{a:[b['own'],b['far'],b['median']] for a,b in q['roles'].items()},q['promotion'],flush=True)
    return out


def witness():
    doc=t.verify_frozen('fresh')
    row=max(doc['rows'],key=lambda q:fair.legal_streak(q)['longest_native_alternating_legal'])
    factual=deepcopy(row)
    for label in factual['tt278']:label.pop('tt352')
    with h.old.base.native.driver.enabled():
        proof=t.G.fresh.replay_record('tt374-guard-frozen-fresh',doc,factual)
    if proof['clearance']['penetration_samples']:
        raise ValueError('Exact saved 4260 controls penetrate the CAD fixture or body')
    out=dict(protocol_sha256=_hash(t.PLAN),source_tape_sha256=_hash(t.file('fresh')),
             streak=fair.legal_streak(row),verification=proof)
    _write(t.ROOT/'longest-native-witness.json',out)
    print('TT374 witness',out['streak'],proof['clearance'],proof['native_sha256'],flush=True)
    return out


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('practice','full','witness'));s=p.parse_args().stage
    {'practice':practice_summary,'full':full,'witness':witness}[s]()
