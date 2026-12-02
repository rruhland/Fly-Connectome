"""Evaluate frozen TT340 archives on old ordinary and genuinely new common later receipts."""
from argparse import ArgumentParser
from collections import Counter, deque
from contextlib import nullcontext
from copy import copy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt340_middle_low_practice as c
from .tt19_view_full_game import digest_json
from .tt49_cumulative_memory import load_rows
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

GAME=c.GAME
PRACTICE=c.PRACTICE
BANKS={'entry':c.SOURCE,'ordinary':c.tape('ordinary-live'),'mixed':c.tape('mixed-live')}
HOLD=('reused-ordinary','new-later','fresh-ordinary')
FRESH_GATE=c.ROOT/'ordinary-promotion-gate.json'


def before_active():
    c.checked()
    for role in PRACTICE:c.confirm(role)


def eval_tape(group,role):return c.tape(group+'-'+role)


def run(group,role):
    before_active();s=c.deck(group); p=_read(s); scope=group=='new-later'; bank=BANKS[role]; out=eval_tape(group,role)
    if group=='fresh-ordinary' and (not FRESH_GATE.exists() or not _read(FRESH_GATE)['opens']):
        raise ValueError('The presealed fresh-ordinary advancement rule has not passed')
    if group=='reused-ordinary' and role=='entry':return old_reference()
    prior=c.SOURCE if scope else bank; orig=GAME.MP.play
    g=c.supply.teacher(c.later_evaluation) if scope else nullcontext()
    sig=_read(bank)['rows'][-1]['memory']['after']
    alt_rows=load_rows(bank) if scope else None
    def shots(f):
        if Path(f)!=GAME.FEEDS:raise ValueError('Wrong sealed feed manifest')
        return {int(k):v for k,v in p['shots'].items()}
    def play(*a,**kw):
        issued,arena,pl,c0=0,a[0],a[10],a[7];when=None
        if not scope:return orig(*a,**kw)
        alternate=copy(pl.priors);alternate.online=deque(alt_rows,maxlen=len(alt_rows)); step,exchange=pl.step,arena.exchange
        if hasattr(alternate,'stamp'):alternate.stamp=None
        if alternate.digest()!=sig:raise ValueError('Frozen later bank bytes do not match training boundary')
        def decide(*b,**k):
            if when is None or role=='entry':return step(*b,**k)
            with patch.object(pl,'priors',alternate):return step(*b,**k)
        def actual(*b,**k):
            nonlocal issued,when
            out=exchange(*b,**k);issued+=1
            if when is None and any(e['kind']=='legal_return' and e['side']==1 for e in out[-1]['events']):
                # The measured launcher is not an earned arm stroke.
                if c.base.native.audit(arena.events,opening_side=1)['learner']==1:when=issued
            return out
        with patch.object(pl,'step',decide),patch.object(arena,'exchange',actual):r=orig(*a,**kw)
        if alternate.digest()!=sig:raise ValueError('Frozen alternate bank changed during the assay')
        if any(q['portfolio']!=c.later_evaluation(c0,q['leg']) for q in r['placements']['requested']):
            raise ValueError('Unexpected later challenge law')
        r['tt340_shared']=dict(own_score_switch_after_controls=when,assigned_role=role,pre_switch_bank=r['memory']['before'],
                              effective_later_bank=sig,actual_alternate_path_used=bool(role!='entry' and when))
        return r
    with (g,patch.object(GAME,'checked',lambda:p),patch.object(GAME,'CAP',p['cap']),
          patch.object(GAME.MP,'measured_launches',shots),patch.object(GAME.MP,'play',play),
          patch.object(GAME.active,'Trace',c.supply.Trace),c.base.native.driver.enabled()):
        GAME.evaluate(role=group+'-'+role,plan=s,path=out,source=prior,draw_count=len(p['assessment']))
    return finished(group,role)


def old_reference():
    d=c.control.finished('stock');p=_read(c.deck('reused-ordinary'));a=d['cards'][:c.REUSE]
    if a!=p['assessment'] or d['carry_sha256']!=_hash(c.SOURCE) or any(
            r['shot']!=p['shots'][str(x['id'])] for r,x in zip(d['rows'][:c.REUSE],a,strict=True)):
        raise ValueError('Reused ordinary reference is not exact same prior/measured draw')
    return dict(d,cards=a,rows=d['rows'][:c.REUSE])


def finished(group,role):
    if group=='reused-ordinary' and role=='entry':return old_reference()
    p=_read(c.deck(group)); f=eval_tape(group,role);d=_read(f); used=c.SOURCE if group=='new-later' else BANKS[role]
    if (d['carry_sha256']!=_hash(used) or d['plan_sha256']!=_hash(c.deck(group)) or d['cards']!=p['assessment'] or
            len(d['rows'])!=len(d['cards']) or d['checkpoint_sha256']!=_hash(GAME.weights(f)) or d['mode']!='frozen'):
        raise ValueError('Incomplete or wrong frozen assignment/reused prior')
    with np.load(GAME.weights(used)) as w,np.load(GAME.weights(f)) as q:
        if not all(np.array_equal(w[k],q[k]) for k in ('states','goals','tags')):
            raise ValueError('A frozen bank wrote or lost protected rows')
    return d


def measured(row,o,trace):
    n=o['leg'];out=row['placements']['delivered'];hit=o['near_contact'];xyz=hit['ball'] if hit else None
    w=trace.get('tt338_actual_union_witness');q=trace.get('selection') or {}
    genuine=bool(xyz and abs(xyz[0])<=.25 and -1.55<=xyz[1]<=-1.40 and xyz[2]<1.)
    powered=bool(o['near_landed'] and any(t['leg']==n+1 for t in out))
    hit_opportunity_censored=(not o['near_landed'] and o is out[-1] and
                              bool(row['tt287']['normal_cap'] or row['tt287']['unresolved']))
    disposition=('paid' if o['near_landed'] else 'censored' if hit_opportunity_censored else 'touch_fault' if hit else 'untouched')
    return dict(leg=n,paid=bool(o['near_landed']),powered_answer=powered,contact=xyz,typed=(
                 disposition),
                exact_incoming=arrival(row['events'],o),independent_path=w,strict_actual_low_contact=genuine,
                strict_fully_observed_low=w is not None,strict_positive_arrival=bool(w or genuine),
                native_teaching_slot=q.get('stratum','').startswith('tt338-native-'),
                contact_censors=int(bool(trace.get('tt324',{}).get('contact_censors_remaining_depth'))))


def summarize(d):
    counter=Counter(); rows=[]
    for card,r in zip(d['cards'],d['rows'],strict=True):
        inbound=r['placements']['delivered']; traced=[]; n=len(inbound); requests=r['placements']['requested']; m={t['leg'] for t in inbound}
        for o,trace in zip(inbound,r['tt278'],strict=True):
            q=measured(r,o,trace);traced.append(q)
            typ='later' if o['leg'] else 'opening';counter[typ+'_legal_receive']+=1;counter[typ+'_'+q['typed']]+=1
            if typ=='later':
                counter['later_true_low_middle_offers']+=q['strict_positive_arrival']
                counter['later_true_low_middle_pays']+=q['strict_actual_low_contact'] and q['paid']
                counter['later_true_low_middle_paid_answered']+=q['strict_actual_low_contact'] and q['powered_answer']
                counter['actual_teacher_legal_delivery']+=q['native_teaching_slot']
                counter['actual_teacher_true_low_receive']+=q['native_teaching_slot'] and q['strict_positive_arrival']
                counter['actual_teacher_paid_true_low']+=q['native_teaching_slot'] and q['strict_actual_low_contact'] and q['paid']
        for j,q in enumerate(requests):
            alternative=any(v.get('stratum','').startswith('tt338-native-') for v in q['portfolio'])
            counter['actual_teacher_menu_calls']+=alternative
            counter['teacher_menu_fallback_legal']+=bool(alternative and q['leg'] in m and
                                                        not any(o['leg']==q['leg'] and o['native_teaching_slot'] for o in traced))
            if q['leg'] in m:continue
            end=requests[j+1]['time_s'] if j+1<len(requests) else float('inf')
            feed=any(e['kind']=='legal_return' and e['side']==1 and q['time_s']<=e['time']<end for e in r['events'])
            counter['missing_actual_far_reply_on_legal_feed' if feed else 'no_legal_far_feed']+=1
        if n!=r['score']['opponent'] or r['score']['learner']!=sum(x['paid'] for x in traced):
            raise ValueError('A real physical ball was lost in the reporting ledger')
        counter['newly_earned_fragments']+=r['planner'].get('credited_fragments',0)
        rows.append(dict(id=card['id'],arm_far=[r['score']['learner'],r['score']['opponent']],offers=traced))
    own=[q['arm_far'][0] for q in rows];far=[q['arm_far'][1] for q in rows]
    return dict(counts=dict(counter),total=[sum(own),sum(far)],median=float(np.median(own)),max=max(own),
                zero=own.count(0),thresholds={str(k):sum(v>=k for v in own) for k in (5,15,30,100)},rows=rows)


def paired(groups,*,later):
    roles=list(groups);res={}; found={}
    for k in roles[1:]:
        pairs=[]; counts=Counter()
        for x,a,b in zip(groups['entry']['cards'],groups['entry']['rows'],groups[k]['rows'],strict=True):
            arr=[{o['leg']:o for o in s['placements']['delivered']} for s in (a,b)]
            if later:
                t=a['tt340_shared']['own_score_switch_after_controls']; u=b['tt340_shared']['own_score_switch_after_controls']
                cut=t if t is not None else len(a['actions']); end=cut*c.base.native.DT+1e-8
                events=[digest_json([e for e in s['events'] if e['time']<=end]) for s in (a,b)]
                before=(t==u and a['actions'][:cut]==b['actions'][:cut] and events[0]==events[1]); counts['common_prefix']+=before
                leg=1
            else:
                before=None;leg=0
            o=[d.get(leg) for d in arr]; ids=[arrival(s['events'],q) if q else None for s,q in zip((a,b),o,strict=True)]
            equal=bool(ids[0] and ids[0]==ids[1]); counts['exact_target_arrival']+=equal
            classes=[]
            for s,q in zip((a,b),o,strict=True):
                t=next((r for r in s['tt278'] if r['leg']==leg),None)
                classes.append(measured(s,q,t) if q else None)
            strict=bool(equal and any(r and r['strict_positive_arrival'] for r in classes))
            counts['exact_strict_middle_low']+=strict
            if equal:
                paid=tuple(r['paid'] for r in classes)
                counts[f'exact_paid_{int(paid[0])}_{int(paid[1])}']+=1
                if strict:
                    counts[f'exact_strict_paid_{int(paid[0])}_{int(paid[1])}']+=1
                    if paid==(False,True) and classes[1]['powered_answer']:
                        counts['new_exact_low_middle_paid_answered']+=1
                        found.setdefault(k,[]).append(x['id'])
            pairs.append(dict(id=x['id'],returned=[r['score']['learner'] for r in (a,b)],physical_receipts=ids,
                             shared_identical_pre_score_prefix=before,strict_same_ball=strict,actual=classes,
                             first_command_difference=next((j for j,(u,v) in enumerate(zip(a['actions'],b['actions'])) if u!=v),None),
                             same_all_commands_and_events=(a['actions']==b['actions'] and a['events']==b['events'])))
        res[k]=dict(counts=dict(counts),pair_difference=GAME.paired_delta([r['returned'][1]-r['returned'][0] for r in pairs]),rows=pairs)
    return res,found


def report(group):
    before_active(); d={r:finished(group,r) for r in BANKS}; summary={k:summarize(v) for k,v in d.items()}
    prs,new=paired(d,later=group=='new-later')
    p=dict(scope=group,metrics=summary,actual_same_ball=prs,powered_new_low_rescues=new,
           reused_prior_assessment=group=='reused-ordinary')
    f=c.ROOT/(group+'-results.json');_write(f,p)
    if group=='reused-ordinary':
        a=summary['entry'];b=summary['mixed'];gate=b['total'][0]>a['total'][0] and b['median']>a['median']
        _write(FRESH_GATE,dict(opens=gate,reused_comparison_sha256=_hash(f),presealed_fresh_plan_sha256=_hash(c.deck('fresh-ordinary'))))
    print(group,{k:[r['total'],r['median']] for k,r in summary.items()},new,flush=True)
    return p


def practice_report():
    before_active(); d={k:summarize(c.confirm(k)) for k in PRACTICE};
    _write(c.ROOT/'practice-results.json',dict(modes=d,public_streams={role:[r['tt340_public'] for r in c.confirm(role)['rows']] for role in PRACTICE}))
    print('practice',{k:[r['total'],r['counts']] for k,r in d.items()},flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('group',choices=(*HOLD,'practice'));p.add_argument('role',choices=(*BANKS,'report'));a=p.parse_args()
    if a.group=='practice':practice_report()
    elif a.role=='report':report(a.group)
    else:run(a.group,a.role)
