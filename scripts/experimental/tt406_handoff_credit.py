"""Use only paid actual training handoffs when fitting an additional wide joint residual."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt406_wide_handoff as t
from .tt19_view_full_game import digest_json
from .tt39_turn_time import turn_time
from .tt4_transfer_trial import _hash,_read,_write


def crossed(r,old,tick):
    s=r['tt406']['sensor'];o=old['tt386']['sensor']
    a=np.asarray(r['actions'][:tick]);b=np.asarray(old['actions'][:tick])
    if a.shape!=b.shape or len(s)<=tick or len(o)<=tick:return False,None,None,None
    u=float(abs(a-b).max(initial=0.))
    qs=np.asarray([x['q'] for x in s[:tick+1]]);qo=np.asarray([x[2] for x in o[:tick+1]])
    enc=float(np.max(abs(qs-qo)))
    camera=[x['x'] for x in s[:tick+1]]==[x[1] for x in o[:tick+1]]
    check=lambda x:[e for e in x['events'] if e['time']<=tick*t.C.DT+1e-9]
    same=check(r)==check(old)
    return u<=1e-10 and enc<=1e-9 and camera and same,u,enc,camera


def guards(old):
    output=[];history=old['tt386']['sensor'];keys=old['tt406']['inbound_keys']
    for ball in old['placements']['delivered']:
        # This is factual old paid experience. The hitting event is used only
        # to attest the eligible source reward, not a runtime pose or label.
        if not ball['near_landed']:continue
        before=int(np.ceil(ball['far_contact']['time']/t.C.DT))
        cutoff=turn_time([(i,v[1]) for i,v in enumerate(history) if i>=before
                          and i*t.C.DT<ball['near_contact']['time']+.20])
        if cutoff is None:cutoff=int(np.ceil(ball['near_contact']['time']/t.C.DT))
        output.extend(k for i,k in keys[before:int(np.floor(cutoff))+1] if k is not None)
    return output


def learn():
    p=t.seal();base=t.ROOT/'practice-base.json.gz';teach=t.ROOT/'practice-teach.json.gz'
    a=t.L.h.finished(base,t.N['practice']);b=t.L.h.finished(teach,t.N['practice'])
    if a['cards']!=b['cards'] or a['cards']!=p['decks']['practice']['assessment']:
        raise ValueError('No alternate release or opponent substitution permitted')
    frozen_fitter=_hash(Path(__file__)); pins={str(base):_hash(base),str(teach):_hash(teach)}
    if t.FIT.exists():
        q=_read(t.FIT)
        if q['source']!=pins or q['fitter_sha256']!=frozen_fitter or q['plan_sha256']!=_hash(t.PLAN):
            raise ValueError('Practice receipt no longer matches the frozen course')
        return q
    evidence=[];examples=[];protect=[];tallies=Counter(); paid_examples=set(); exact_rescues=set()
    for card,old,r in zip(a['cards'],a['rows'],b['rows'],strict=True):
        sensor=r['tt406']['sensor'];attempts=r['tt406']['attempts'];i=card['id']
        current={q['leg']:q for q in r['placements']['delivered']}
        before={q['leg']:q for q in old['placements']['delivered']}
        u=np.asarray(r['actions'])
        protect.extend(guards(old))
        exact_prefix,motor_error,enc_error,camera=crossed(r,old,attempts[0]['tick']) if attempts else (None,None,None,None)
        if attempts and not exact_prefix:
            raise ValueError(f'{i} the teacher changed actual reached state before the protocol handoff')
        if not attempts and r['actions']!=old['actions']:
            if np.max(abs(np.asarray(r['actions'])-old['actions']))>1e-10:
                raise ValueError('No handoff should preserve the prior direct actor')
        receipts=[]
        for x in attempts:
            tick=x['tick'];j=x['prior'];motion=[s for s in sensor if s['owner']==tick]
            contact=current.get(j);old_ball=before.get(j)
            changed=next((k['tick'] for k in motion if np.max(abs(u[k['tick']]-k['u']))>.002),None)
            paid=bool(contact and contact['near_landed']);answered=paid and j+1 in current
            same=bool(old_ball and contact and t.L.h.arrival(r['events'],contact)==t.L.h.arrival(old['events'],old_ball))
            same_before=bool(same and old_ball['near_landed'])
            support=[]
            if answered and not same_before and changed is not None:
                receive=contact['far_contact']['time'];native_touch=contact['near_contact']['time']/t.C.DT
                last=turn_time([(s['tick'],s['x']) for s in sensor[tick:tick+37]])
                # Only public reversal cuts the command lesson. The native touch
                # checks there really was altered motion before the actual legal hit.
                if last is not None and changed<=native_touch:
                    support=[s for s in motion if s['phase']==-1 and s['key'] is not None
                             and receive<=s['tick']*t.C.DT and s['tick']<=last+.25]
                    if not any(s['tick']>=changed for s in support):support=[]
            for s in support:
                k=s['tick'];examples.append((s['key'],u[k,:5]-np.asarray(s['u'])[:5],i,1. if same else .60))
            if support:paid_examples.add(i)
            if support and same and not same_before:exact_rescues.add((i,j))
            state=next((z['tt381'] for z in r['tt278'] if z['leg']==j),{})
            touched=bool(contact and contact['near_contact'])
            if support:
                q=state.get('native_center_at_contact')
                tallies['credited_receives']+=1;tallies['credited_same_input']+=same
                tallies['credited_later']+=j>0
                tallies['credited_true_low']+=bool(q and q[2]<1.)
                tallies['credited_true_high']+=bool(q and q[2]>=1.25)
                tallies['credited_left_right_of_middle']+=bool(q and abs(q[0])>.20)
            tallies['all_teacher_invitations']+=1
            tallies['teacher_actual_paid_answered']+=answered
            tallies['teacher_actual_changed_and_paid']+=bool(answered and changed is not None)
            receipts.append(dict(leg=j,tick=tick,first_changed=changed,real_received=bool(contact),touched=touched,paid=paid,
                               powered_answer=answered,exactly_shared=bool(same),prior_exact_payment=bool(same_before),
                               actual_near_center=state.get('native_center_at_contact'),teaching_rows=len(support),
                               actual_physically_lower=state.get('lower_full_timed') or state.get('actual_deep_lower_contact'),
                               actual_physically_upper=state.get('upper_timed') or state.get('actual_upper_contact'),
                               intended_opponent_mode=next((v['mode'] for v in r['tt381']['invitations'] if v['leg']==j),None)))
        evidence.append(dict(id=i,prior_score=[old['score']['learner'],old['score']['opponent']],
                             teacher_score=[r['score']['learner'],r['score']['opponent']],exact_prefix=exact_prefix,
                             max_abs_prefixed_command_error=motor_error,max_abs_at_handoff_encoder_error=enc_error,
                             exact_pre_and_at_handoff_camera=camera,coaching=receipts))
    with np.load(t.C.MODEL) as original:
        center=original['x'][original['sign']==-1]
    with np.load(t.incumbent.MODEL) as old:
        corrected=old['key']
    original_controls=len(protect)
    protect=np.concatenate((center,corrected,np.asarray(protect).reshape(-1,center.shape[1])))
    advance=(tallies['credited_receives']>=8 and len(paid_examples)>=4 and len(exact_rescues)>=3 and len(examples)>=t.K)
    if advance:
        key,correction,ids,weights=map(np.asarray,zip(*examples,strict=True))
        np.savez_compressed(t.MODEL,key=key,correction=correction,id=ids,weight=weights,protect=protect)
    result=dict(plan_sha256=_hash(t.PLAN),fitter_sha256=frozen_fitter,source=pins,advance=advance,
                model_sha256=_hash(t.MODEL) if advance else None,actual_intervention=sorted(paid_examples),
                exact_new_paid_powered=sorted(exact_rescues),teacher_counts=dict(tallies),rows=evidence,
                learned_signed_correction_rows=len(examples),protected_paid_neighbor_rows=dict(
                    prior_center=len(center),prior_center_handoffs=len(corrected),matched_wide_practice=original_controls))
    _write(t.FIT,result)
    print('TT406 new real cases',sorted(exact_rescues), 'all actual credits',tallies,'draft size',len(examples),
          'held advance',advance,flush=True)
    return result


if __name__=='__main__':learn()
