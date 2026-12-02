"""Report realized TT352 high offers and exact inactive witness inheritance."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt352_high_learning as h
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write


def path(r,events):
    return next(e['time'] for e in events if e.get('collider')=='rival_racket' and e['kind']=='separation'
                and r['far_contact']['time']<=e['time']<=r['near_bounce']['time'])


def offer(positions,leg):return next((q for q in positions['delivered'] if q['leg']==leg),None)
def reference(i):return h.ROOT/('held-inactive-'+str(i)+'.json.gz')


def inactive():
    p=h.seal();src=h.tape('later-entry'); d=h.finished(src,h.N)
    for c,r in zip(d['cards'],d['rows'],strict=True):
        i=c['id']; f=reference(i); n=r['tt352']['first_own_score_control']; early=h.high.later.feed_prefix(c,r,1)
        receipt=dict(protocol_sha256=_hash(h.PLAN),source_sha256=_hash(src),id=i)
        if f.exists():
            prior=_read(f)
            if any(prior[k]!=v for k,v in receipt.items()):raise ValueError('Old inactive receipt changed before resumption')
            continue
        if n is None:
            assert early is None
            _write(f,dict(receipt,eligible=False));continue
        if n!=early['prefix_controls']:raise ValueError('Physical first earned public score clock changed')
        with (h.opponent('matched'),h.old.base.native.driver.enabled(),h.high.narrow.prior.centered(d['ready']),closing(h.OP.arena()) as arena):
            arena.launch(r['shot'],card=c);arena.partner.reset(seed=c['seed']);trace=h.HighTrace(arena);u=[]
            with patch.object(arena,'_contacts',trace.capture):
                for j in range(arena.max_steps):
                    x=r['actions'][j] if j<n else np.zeros(arena.action_size)
                    _,_,end,cap,_=arena.exchange(x,np.zeros(5));u.append(list(x))
                    if end or cap or j>=n and arena.rival_returns>=2 and arena._last_hitter==1:break
            e=arena.events; positions=arena.point_placements();x=offer(positions,1)
            previous=offer(positions,0)
            checked=(previous is not None and arrival(e,previous)==early['input_before_paid'] and
                     digest_json(u[:n])==early['commands_sha256'] and
                     digest_json([t for t in e if t['time']<=n*h.DT+1e-9])==early['source_native_prefix_sha256'])
            timed=h.high.later.timed_path(trace,x,e) if x else np.empty((0,10))
            proofs=[w for w in h.OP.atlas().scan(timed) if w['cell'][1]>=25 and w['state'][3]>=1.25]
            receipt.update(eligible=True,case=early,prefix_exact=checked,proofs=proofs,path=timed.tolist(),
                           events=e,placements=positions,actions=u,search=arena.partner.high_log)
        _write(f,receipt)
        print('inactive',i,checked,len(proofs),flush=True)


def matched_grading(r,o,q,d):
    if not d or not d['eligible']:
        return None
    histories=(q['post_bounce_native'],d['path']); lead=d['case']['prefix_controls']; before=o['leg']==1
    prev=offer(r['placements'],0); off=offer(d['placements'],1)
    prefix=bool(before and prev and arrival(r['events'],prev)==d['case']['input_before_paid'] and
                digest_json(r['actions'][:lead])==d['case']['commands_sha256'] and
                digest_json([e for e in r['events'] if e['time']<=lead*h.DT+1e-9])==d['case']['source_native_prefix_sha256'])
    same=bool(off and arrival(d['events'],off)==q['separation_bounce_contact_sha256'])
    common=min(len(v) for v in histories); eq=bool(common and histories[0][:common]==histories[1][:common]);
    # No inference if we merely lose the track. Only an actual near collision can censor the witness.
    hit=o['near_contact']; hit_phase=(hit['time']-path(o,r['events'])) if hit else None
    stored=[w for w in d['proofs'] if w['state'][3]>=1.25 and w['cell'][1]>=25]
    inherited=[w for w in stored if w['state'][0]+1e-9>=hit_phase] if prefix and same and common>=2 and eq and hit and d.get('prefix_exact',True) else []
    return dict(shared_future_sha256=same,exact_prior_paid_prefix=prefix,common_knots=common,common_exact=eq,
                inactive_high_proofs=stored,inactive_prefix_verified=d.get('prefix_exact',True),
                actual_touch_phase_s=hit_phase,inherit=inherited)


def report_row(c,r,commission=None):
    out=[]; placed=r['placements']; inbound=placed['delivered']; stages=placed['requested'];counts=Counter()
    for o,t in zip(inbound,r['tt278'],strict=True):
        k=o['leg'];q=t['tt352']; active=q['proofs']; paired=matched_grading(r,o,q,commission) if k==1 else None
        graft=[] if not paired else paired['inherit']; hit=o['near_contact']; actual=q['actual_ball_at_contact']
        native_paid=bool(o['near_landed']);answered=bool(native_paid and offer(placed,k+1));
        censored=bool(o is inbound[-1] and not hit and (r['tt287']['normal_cap'] or r['tt287']['unresolved']))
        kind='paid' if native_paid else 'touched_fault' if hit else 'censored' if censored else 'untouched'
        leg='later' if k else 'opening';signal=bool(active or graft)
        counts[leg+'_real_offers']+=1;counts[leg+'_'+kind]+=1
        counts['actual_timed_high']+=bool(active); counts['matched_height_only_after_touch']+=bool(graft and not active)
        counts[leg+'_timed_high']+=bool(active)
        counts['high_flight_total']+=signal;counts['high_flight_'+kind]+=signal
        counts['high_flight_paid_answered']+=signal and answered
        counts['actual_high_touch']+=q['actual_high_contact'];counts['actual_high_touch_paid']+=q['actual_high_contact'] and native_paid
        counts['actual_high_touch_paid_answered']+=q['actual_high_contact'] and answered
        high_attempt=any(v['stratum']=='high_new' for v in stages[k]['portfolio'][:3])
        participant_guess=any(v['leg']==k and v['choice']!='none' for v in r['tt352']['opponent_log'])
        later_teaching=h.enabled(r['tt352']['mode'],c,k)
        counts['teacher_legal_delivery']+=later_teaching
        counts['teacher_high_delivery']+=later_teaching and signal
        counts['pooled_candidate_hit_and_no_supported_path']+=bool(participant_guess and not signal and not hit)
        out.append(dict(leg=k,grade=kind,physical_incoming=q['separation_bounce_contact_sha256'],
            witness_high=active,inactive_match=paired,actual_contact=actual,actual_high_contact=q['actual_high_contact'],
            high_supported=signal,previous_mode=r['tt352']['mode'],teacher_invited=later_teaching,high_proposed=high_attempt,
            pooled_high_planner_passed=participant_guess,prediction_actual_disagreement=participant_guess and not signal,
            powered_answer=answered,terminal_reason=r['events'][-1].get('reason'),selected_option=t['selection']))
    for j,q in enumerate(stages):
        if h.enabled(r['tt352']['mode'],c,q['leg']):counts['teacher_invitations']+=1
        if offer(placed,q['leg']):continue
        end=stages[j+1]['time_s'] if j+1<len(stages) else float('inf')
        counts['far_eligible_failed' if any(e['kind']=='legal_return' and e['side']==1 and q['time_s']<=e['time']<end for e in r['events']) else 'no_legal_feed']+=1
    if r['score']['learner']!=sum(q['grade']=='paid' for q in out) or len(out)!=r['score']['opponent']:
        raise ValueError('A physical score or offer was dropped')
    for k in ('credited_fragments','updates'):counts[k]+=r['planner'].get(k,0)
    exact_first_paid=None; reference_high=None; reference_incoming=None
    if commission and commission['eligible']:
        p=commission['case']; n=p['prefix_controls']; o=offer(placed,0); q=offer(commission['placements'],1)
        exact_first_paid=bool(o and o['near_landed'] and arrival(r['events'],o)==p['input_before_paid'] and
             digest_json(r['actions'][:n])==p['commands_sha256'] and
             digest_json([e for e in r['events'] if e['time']<=n*h.DT+1e-9])==p['source_native_prefix_sha256'])
        reference_high=bool(commission['proofs']); reference_incoming=arrival(commission['events'],q) if q else None
        counts['exact_independent_paid_prefix']+=exact_first_paid
        counts['exact_independent_target_receipt']+=bool(reference_incoming and any(
             x['leg']==1 and x['physical_incoming']==reference_incoming for x in out))
    return dict(id=c['id'],actual_score=[r['score']['learner'],r['score']['opponent']],counts=dict(counts),offers=out,
                original_memory=r['memory'],first_own_score_control=r['tt352']['first_own_score_control'],
                matches_independent_paid_prefix=exact_first_paid,inactive_high_target=reference_high,inactive_target_incoming=reference_incoming,
                actual_native_end=r['tt287'],cpu_s=r['runtime_cpu_s'])


def many(rows):
    c=Counter(); own=[r['actual_score'][0] for r in rows]
    for r in rows:c.update(r['counts'])
    return dict(n=len(rows),counts=dict(c),totals=np.sum([r['actual_score'] for r in rows],axis=0).tolist(),median=float(np.median(own)),
                max=max(own),above={str(k):sum(x>=k for x in own) for k in (5,15,30,100)},rows=rows)


def score(s):
    p=h.seal()
    if s in ('matched-frozen','matched-live'):
        rows=[]
        for m in p['match']:
            f=h.tape(s+'-'+str(m['id']))
            if not f.exists():continue
            d=h.finished(f,1)
            rows.append(report_row(d['cards'][0],d['rows'][0],_read(Path(m['reference']))))
        if not rows:return None
        return many(rows)
    f=h.tape(s)
    if not f.exists():return None
    d=_read(f); rows=[]
    for c,r in zip(d['cards'][:len(d['rows'])],d['rows'],strict=True):
        r0=reference(c['id']); inactive0=_read(r0) if s.startswith('later-') and r0.exists() else None
        rows.append(report_row(c,r,inactive0))
    return many(rows)


def pair(a,b,k):
    out=[]; c=Counter()
    for r,s in zip(a['rows'],b['rows'],strict=True):
        assert r['id']==s['id']
        prefix=[]
        for x,y in zip(r['offers'],s['offers']):
            if x['leg']!=y['leg'] or x['physical_incoming']!=y['physical_incoming']:break
            pay=tuple(int(v['grade']=='paid') for v in (x,y)); high=x['high_supported'] or y['high_supported']
            c[f'common_prefix_paid_{pay[0]}_{pay[1]}']+=1
            if high:c[f'common_prefix_high_paid_{pay[0]}_{pay[1]}']+=1
            prefix.append(dict(leg=x['leg'],paid=list(pay),high=high,actual_receipt=x['physical_incoming']))
        q,z=(next((v for v in t['offers'] if v['leg']==k),None) for t in (r,s));
        same=bool(q and z and q['physical_incoming']==z['physical_incoming']); proof=bool(same and (q['high_supported'] or z['high_supported']))
        if same:
            c['exact_arrival']+=1
            t=tuple(t['grade']=='paid' for t in (q,z));c[f'exact_paid_{int(t[0])}_{int(t[1])}']+=1
            if proof:c[f'exact_high_paid_{int(t[0])}_{int(t[1])}']+=1
        out.append(dict(id=r['id'],physical_same=same,high_proven=proof,branch_offers=[q,z],
                        common_prefix_offers=prefix,physical_scores=[r['actual_score'],s['actual_score']]))
    return dict(counts=dict(c),paired_own_score=h.GAME.paired_delta([z['physical_scores'][1][0]-z['physical_scores'][0][0] for z in out]),rows=out)


def report():
    arms={r:score(r) for r in ('matched-frozen','matched-live',*h.ROLES)}; arms={k:v for k,v in arms.items() if v}
    pairs={}
    for a,b,k,n in [('matched-frozen','matched-live',1,8),('frozen','live',0,h.N),('later-entry','later-carried',1,h.N),('ordinary-entry','ordinary-carried',0,h.N)]:
        if a in arms and b in arms and arms[a]['n']==arms[b]['n']==n:pairs[a+'__'+b]=pair(arms[a],arms[b],k)
    _write(h.ROOT/'results.json',dict(protocol_sha256=_hash(h.PLAN),arms=arms,paired=pairs))
    for name,r in arms.items():print(name,r['n'],r['totals'],r['median'],{k:v for k,v in r['counts'].items() if 'high' in k or 'fail' in k},flush=True)
    for name,r in pairs.items():print(name,r['counts'],flush=True)


def verify():
    p=h.seal(); expected={}
    for name,(scope,learn,mode,_) in h.ROLES.items():
        source=h.tape('live') if name=='ordinary-carried' else h.SOURCE
        expected[name]=(h.path_for(scope),source,learn,mode)
    for m in p['match']:
        for mode,learn in (('frozen',False),('live',True)):
            k=m['id'];expected[f'matched-{mode}-{k}']=(h.path_for('matched-'+str(k)),h.bank(k),learn,'matched')
    result={}
    for name,(plan,source,learn,mode) in expected.items():
        q=_read(plan); dst=h.tape(name); d=h.finished(dst,len(q['assessment'])); origin=_read(source)
        if (d['cards']!=q['assessment'] or d['cap']!=q['cap'] or d['plan_sha256']!=_hash(plan) or
            d['carry_sha256']!=_hash(source) or d['mode']!=('live' if learn else 'frozen')):
            raise ValueError('The full point roles differ from allocation')
        with np.load(h.GAME.weights(source)) as before,np.load(h.GAME.weights(dst)) as after:
            if int(after['serial'])!=int(before['serial'])+len(d['rows']):raise ValueError('Lost complete point at checkpoint boundary')
            if not learn and any(not np.array_equal(before[k],after[k]) for k in ('states','goals','tags')):
                raise ValueError('A protected frozen bank was changed')
        signature=origin['rows'][-1]['memory']['after']; windows=[]
        for c,r in zip(d['cards'],d['rows'],strict=True):
            if (r['memory']['before']!=signature or r['shot']!=q['shots'][str(c['id'])] or
                h.old.base.native.audit(r['events'],opening_side=1)!=r['score'] or
                any(x['portfolio']!=h.portfolio(mode,c,x['leg']) for x in r['placements']['requested'])):
                raise ValueError('Evidence changed in armed motion, official score or high request')
            signature=r['memory']['after']; windows.append(r['tt352']['first_own_score_control'])
        result[name]=dict(points=len(d['rows']),actual_tape_sha256=_hash(dst),actual_checkpoint_sha256=_hash(h.GAME.weights(dst)),
                          source_sha256=_hash(source),prior_after=signature,first_own_public_score_control=windows)
    later_source=h.tape('later-entry'); f=_read(h.tape('live'))['rows'][-1]['memory']['after']
    a=h.finished(later_source,h.N);b=h.finished(h.tape('later-carried'),h.N)
    for c,u,v in zip(a['cards'],a['rows'],b['rows'],strict=True):
        n=u['tt352']['first_own_score_control']; w=_read(reference(c['id']))
        if (n!=v['tt352']['first_own_score_control'] or (n and (u['actions'][:n]!=v['actions'][:n] or
                v['tt352']['effective_later_digest']!=f or not v['tt352']['switched_after_own_score'])) or
            w['source_sha256']!=_hash(later_source) or not w.get('prefix_exact',not w['eligible'])):
            raise ValueError('Held same-receipt/observer boundary changed')
    _write(h.ROOT/'verification.json',dict(roles=result,results_sha256=_hash(h.ROOT/'results.json'),
           protocol_sha256=_hash(h.PLAN),actor_runner_sha256=_hash(Path(h.__file__)),verification_source_sha256=_hash(Path(__file__)),
           inactive_reference_sha256={str(c['id']):_hash(reference(c['id'])) for c in a['cards']},
           physical_points=sum(r['points'] for r in result.values())))
    print('complete native point and checkpoint verification',sum(r['points'] for r in result.values()),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('role',choices=('inactive','report','verify')); a=p.parse_args()
    {'inactive':inactive,'report':report,'verify':verify}[a.role]()
